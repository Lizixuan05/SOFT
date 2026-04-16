"""Global Manager for Manager-Agent-Trainer fault tolerance architecture.

The Manager is responsible for:
1. Accepting connections from all Agents
2. Monitoring heartbeats to detect failures
3. Calculating new topology when failures are detected
4. Coordinating reconfiguration across all surviving agents
"""

import json
import logging
import os
import select
import socket
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Callable

from .protocol import (
    HelloMessage,
    HeartbeatMessage,
    AckMessage,
    TrainerExitMessage,
    ReconfigMessage,
    AckPhase,
    ReconfigMode,
    MessageBuffer,
    encode_message,
)
from .topology_calculator import (
    TopologyConfig,
    TopologyCalculator,
    ReconfigPlan,
)

logger = logging.getLogger(__name__)


class ManagerState(str, Enum):
    """State machine for the manager."""
    INITIALIZING = "INITIALIZING"
    RUNNING = "RUNNING"
    RECONFIGURING = "RECONFIGURING"
    SHUTDOWN = "SHUTDOWN"
    WAITING_DEGRADED = "WAITING_DEGRADED"          # Waiting for DEGRADED_READY acks
    DEGRADED_RUNNING = "DEGRADED_RUNNING"          # Survivors training in degraded mode
    WAITING_MERGE_COMMIT = "WAITING_MERGE_COMMIT"  # Waiting for MERGE_DONE acks


@dataclass
class AgentInfo:
    """Information about a connected agent."""
    rank: int
    ip: str
    hostname: str
    local_rank: int
    pid: int
    socket: socket.socket
    buffer: MessageBuffer = field(default_factory=MessageBuffer)
    last_heartbeat: float = field(default_factory=time.time)
    trainer_alive: bool = True
    trainer_pid: int = 0
    connected: bool = True
    ack_received: Dict[str, bool] = field(default_factory=dict)


class FaultToleranceManager:
    """Global manager for fault-tolerant distributed training.
    
    This class implements a TCP server that:
    - Accepts connections from agents
    - Monitors heartbeats
    - Detects failures when heartbeats timeout
    - Coordinates topology reconfiguration
    """
    
    def __init__(
        self,
        expected_world_size: int,
        topology: TopologyConfig,
        heartbeat_timeout: float = 30.0,
        heartbeat_interval: float = 15.0,
        phase_ack_timeout: float = 120.0,
        reconfig_resend_interval: float = 5.0,
        master_addr: str = "localhost",
        master_port: int = 29500,
        on_failure_callback: Optional[Callable[[Set[int]], None]] = None,
        total_microbatches: Optional[int] = None,
    ):
        """Initialize the fault tolerance manager.
        
        Args:
            expected_world_size: Number of agents expected to connect
            topology: Current topology configuration
            heartbeat_timeout: Seconds before declaring an agent dead
            heartbeat_interval: Expected interval between heartbeats
            master_addr: Master address for trainer process groups
            master_port: Base master port for trainer process groups
            on_failure_callback: Optional callback when failure is detected
            total_microbatches: Total microbatches for reconfig allocation (from training config).
        """
        self.expected_world_size = expected_world_size
        self.heartbeat_timeout = heartbeat_timeout
        self.heartbeat_interval = heartbeat_interval
        self.phase_ack_timeout = phase_ack_timeout
        self.reconfig_resend_interval = reconfig_resend_interval
        self.master_addr = master_addr
        self.master_port = master_port
        self.on_failure_callback = on_failure_callback
        self._total_microbatches = total_microbatches
        
        # State
        self.state = ManagerState.INITIALIZING
        self._lock = threading.RLock()
        self._agents: Dict[int, AgentInfo] = {}
        self._next_temp_rank = -1
        self._server_socket: Optional[socket.socket] = None
        self._admin_socket: Optional[socket.socket] = None
        self._running = False
        self._reconfig_epoch = 0
        self._current_reconfig: Optional[ReconfigPlan] = None
        # --- seamless failover ---
        self._degraded_dead_ranks: Set[int] = set()  # dead set for current degrade
        self._waiting_degraded_started_at: Optional[float] = None
        self._last_degraded_broadcast_at: float = 0.0
        
        # Topology calculator
        self._topo_calculator = TopologyCalculator(
            current_topology=topology,
            master_addr=master_addr,
            base_port=master_port,
        )
        
        # Threads
        self._accept_thread: Optional[threading.Thread] = None
        self._monitor_thread: Optional[threading.Thread] = None
        self._recv_thread: Optional[threading.Thread] = None
        self._admin_thread: Optional[threading.Thread] = None
        self._admin_sock_path: Optional[str] = None

    def _is_runtime_monitor_state(self) -> bool:
        """Whether heartbeat monitor should detect new failures in current state."""
        return self.state in (ManagerState.RUNNING, ManagerState.DEGRADED_RUNNING)

    def _is_reconfig_transient_state(self) -> bool:
        """Whether a reconfiguration transaction is currently in-flight."""
        return self.state in (
            ManagerState.RECONFIGURING,
            ManagerState.WAITING_DEGRADED,
            ManagerState.WAITING_MERGE_COMMIT,
        )
    
    def start_server(self, host: str = "0.0.0.0", port: int = 29600) -> None:
        """Start the manager server.
        
        Args:
            host: Host to bind to
            port: Port to listen on
        """
        self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_socket.bind((host, port))
        self._server_socket.listen(self.expected_world_size + 5)
        self._server_socket.setblocking(False)
        
        self._running = True
        
        # Start threads
        self._accept_thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._admin_thread = threading.Thread(target=self._admin_loop, daemon=True)
        
        self._accept_thread.start()
        self._recv_thread.start()
        self._monitor_thread.start()
        self._start_admin_server(default_port=port)
        self._admin_thread.start()
        
        logger.info(f"Manager started on {host}:{port}, expecting {self.expected_world_size} agents")

    def _start_admin_server(self, default_port: int) -> None:
        """Start local admin control socket (Unix) for test utilities (e.g., fault injection)."""
        # Tie to manager listen port to avoid collisions across concurrent jobs.
        path = os.environ.get("FT_MANAGER_ADMIN_SOCK", "").strip() or f"/tmp/ft_manager_admin_{int(default_port)}.sock"
        self._admin_sock_path = path
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.bind(path)
            s.listen(8)
            self._admin_socket = s
            logger.info("Manager admin socket listening at %s", path)
        except Exception as e:
            logger.error("Failed to start admin socket at %s: %s", path, e)
            self._admin_socket = None
    
    def shutdown(self) -> None:
        """Shutdown the manager."""
        self._running = False
        self.state = ManagerState.SHUTDOWN
        
        # Close all agent connections
        with self._lock:
            for agent in self._agents.values():
                try:
                    agent.socket.close()
                except Exception as e:
                    logger.debug(f"Failed to close agent socket during shutdown: {e}")
            self._agents.clear()
        
        # Close server socket
        if self._server_socket:
            try:
                self._server_socket.close()
            except Exception as e:
                logger.debug(f"Failed to close server socket during shutdown: {e}")

        # Close admin socket
        if self._admin_socket:
            try:
                self._admin_socket.close()
            except Exception as e:
                logger.debug(f"Failed to close admin socket during shutdown: {e}")
            self._admin_socket = None
        if self._admin_sock_path:
            try:
                if os.path.exists(self._admin_sock_path):
                    os.remove(self._admin_sock_path)
            except OSError:
                pass
        
        logger.info("Manager shutdown complete")

    def _admin_loop(self) -> None:
        """Accept local admin control messages (JSON-line over Unix socket)."""
        while self._running:
            try:
                s = self._admin_socket
                if s is None:
                    time.sleep(0.2)
                    continue
                conn, _ = s.accept()
                try:
                    data = b""
                    while b"\n" not in data:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        data += chunk
                    line = data.split(b"\n", 1)[0].strip()
                    if not line:
                        continue
                    msg = json.loads(line.decode("utf-8"))
                    if isinstance(msg, dict) and msg.get("type") == "INJECT_FAILURE":
                        rank = int(msg.get("rank"))
                        logger.warning("Admin requested fault injection rank=%s", rank)
                        self.inject_failure(rank)
                finally:
                    try:
                        conn.close()
                    except OSError:
                        pass
            except Exception as e:
                if self._running:
                    logger.debug("Admin loop error: %s", e)
                    time.sleep(0.1)
    
    def wait_for_all_agents(self, timeout: float = 300.0) -> bool:
        """Wait for all expected agents to connect.
        
        Args:
            timeout: Maximum time to wait in seconds
        
        Returns:
            True if all agents connected, False if timeout
        """
        start = time.time()
        while time.time() - start < timeout:
            with self._lock:
                if len(self._agents) >= self.expected_world_size:
                    self.state = ManagerState.RUNNING
                    logger.info(f"All {self.expected_world_size} agents connected")
                    return True
            time.sleep(0.1)
        
        logger.warning(f"Timeout waiting for agents. Got {len(self._agents)}/{self.expected_world_size}")
        return False
    
    def _accept_loop(self) -> None:
        """Accept new agent connections."""
        while self._running:
            try:
                readable, _, _ = select.select([self._server_socket], [], [], 1.0)
                if readable:
                    conn, addr = self._server_socket.accept()
                    conn.setblocking(False)
                    logger.info(f"New connection from {addr}")
                    # Agent will send HELLO message, handled in recv loop
                    # Temporarily store with negative rank until HELLO received
                    with self._lock:
                        temp_rank = self._next_temp_rank
                        self._next_temp_rank -= 1
                        self._agents[temp_rank] = AgentInfo(
                            rank=temp_rank,
                            ip=addr[0],
                            hostname="",
                            local_rank=0,
                            pid=0,
                            socket=conn,
                        )
            except Exception as e:
                if self._running:
                    logger.error(f"Error accepting connection: {e}")
    
    def _recv_loop(self) -> None:
        """Receive messages from all agents."""
        while self._running:
            try:
                with self._lock:
                    sockets = [(rank, agent.socket) for rank, agent in self._agents.items() 
                              if agent.connected]
                
                readable, _, errored = select.select(
                    [s for _, s in sockets],
                    [],
                    [s for _, s in sockets],
                    1.0
                )
                
                # Handle errors and readable sockets
                for sock in errored + readable:
                    self._handle_socket(sock, is_error=(sock in errored))
                    
            except Exception as e:
                if self._running:
                    logger.error(f"Error in recv loop: {e}")
                    time.sleep(0.1)
    
    def _find_agent_by_socket(self, sock: socket.socket) -> Optional[AgentInfo]:
        """Find agent by socket. Must be called with lock held."""
        for agent in self._agents.values():
            if agent.socket == sock:
                return agent
        return None

    def _socket_still_belongs_to_agent(self, sock: socket.socket, agent: AgentInfo) -> bool:
        """Check socket->agent mapping under lock to avoid stale agent references."""
        with self._lock:
            current = self._find_agent_by_socket(sock)
            return current is agent

    def _mark_agent_disconnected(self, agent: AgentInfo) -> None:
        """Mark agent disconnected and trigger failure detection if real rank."""
        with self._lock:
            agent.connected = False
            if agent.rank >= 0:
                self._trigger_failure_detection({agent.rank})

    def _handle_socket(self, sock: socket.socket, is_error: bool = False) -> None:
        """Handle socket event (error or readable)."""
        # Find agent
        with self._lock:
            agent = self._find_agent_by_socket(sock)
            if agent is None:
                return
        
        if is_error:
            logger.warning(f"Agent rank {agent.rank} disconnected (socket error)")
            self._mark_agent_disconnected(agent)
            return

        try:
            data = sock.recv(4096)
            if not self._socket_still_belongs_to_agent(sock, agent):
                logger.debug("Socket mapping changed while handling recv; dropping stale data")
                return
            if not data:
                logger.warning(f"Agent rank {agent.rank} disconnected (EOF)")
                self._mark_agent_disconnected(agent)
                return
            
            # Feed data to buffer and process messages
            agent.buffer.feed(data)
            for msg in agent.buffer.get_messages():
                self._handle_message(agent, msg)
                
        except BlockingIOError:
            pass
        except Exception as e:
            logger.error(f"Error receiving from rank {agent.rank}: {e}")
    
    def _handle_message(self, agent: AgentInfo, msg) -> None:
        """Handle a received message."""
        if isinstance(msg, HelloMessage):
            self._handle_hello(agent, msg)
        elif isinstance(msg, HeartbeatMessage):
            self._handle_heartbeat(agent, msg)
        elif isinstance(msg, AckMessage):
            self._handle_ack(agent, msg)
        elif isinstance(msg, TrainerExitMessage):
            self._handle_trainer_exit(agent, msg)
        else:
            logger.warning(f"Unknown message type from rank {agent.rank}: {type(msg)}")
    
    def _handle_hello(self, agent: AgentInfo, msg: HelloMessage) -> None:
        """Handle HELLO message (agent registration)."""
        old_rank = agent.rank
        
        with self._lock:
            # Update agent info
            agent.rank = msg.rank
            agent.ip = msg.ip
            agent.hostname = msg.hostname
            agent.local_rank = msg.local_rank
            agent.pid = msg.pid
            agent.last_heartbeat = time.time()
            
            # Move from temp rank to real rank
            if old_rank < 0 and old_rank in self._agents:
                del self._agents[old_rank]
            self._agents[msg.rank] = agent
        
        logger.info(f"Agent registered: rank={msg.rank}, ip={msg.ip}, hostname={msg.hostname}")
    
    def _handle_heartbeat(self, agent: AgentInfo, msg: HeartbeatMessage) -> None:
        """Handle heartbeat message."""
        with self._lock:
            agent.last_heartbeat = time.time()
            agent.trainer_alive = msg.trainer_alive
            agent.trainer_pid = msg.trainer_pid
        
        logger.debug(f"Heartbeat from rank {msg.rank}, trainer_alive={msg.trainer_alive}")
    
    def _handle_ack(self, agent: AgentInfo, msg: AckMessage) -> None:
        """Handle ACK message during reconfiguration. Match by epoch only."""
        with self._lock:
            if msg.epoch != self._reconfig_epoch:
                logger.warning(
                    f"ACK from rank {msg.rank} for epoch {msg.epoch}, current={self._reconfig_epoch}; ignoring"
                )
                return
            agent.ack_received[msg.phase] = msg.success
            if not msg.success:
                logger.error(f"Rank {msg.rank} failed phase {msg.phase}: {msg.error}")
            self._check_ack_completion(msg.phase)
    
    def _handle_trainer_exit(self, agent: AgentInfo, msg: TrainerExitMessage) -> None:
        """Handle trainer exit notification."""
        with self._lock:
            agent.trainer_alive = False
        
        logger.warning(f"Trainer exit from rank {msg.rank}, exit_code={msg.exit_code}, expected={msg.expected}")
        
        if not msg.expected:
            self._trigger_failure_detection({msg.rank})

    def _send_bytes_with_retry(
        self, sock: socket.socket, data: bytes, max_blocking_retries: int = 20, retry_sleep_s: float = 0.01,
    ) -> bool:
        """Reliable send on non-blocking socket with explicit BlockingIOError retries."""
        sent = 0
        blocked_retries = 0
        while sent < len(data):
            try:
                n = sock.send(data[sent:])
                if n == 0:
                    raise ConnectionError("socket connection broken")
                sent += n
                blocked_retries = 0
            except BlockingIOError:
                blocked_retries += 1
                if blocked_retries > max_blocking_retries:
                    return False
                time.sleep(retry_sleep_s)
            except InterruptedError:
                continue
        return True
    
    def _monitor_loop(self) -> None:
        """Monitor heartbeats and detect failures."""
        while self._running:
            try:
                time.sleep(self.heartbeat_interval / 2)
                self._check_waiting_degraded_progress()

                if not self._is_runtime_monitor_state():
                    continue
                
                dead_ranks = self._detect_dead_ranks()
                if dead_ranks:
                    self._trigger_failure_detection(dead_ranks)
                    
            except Exception as e:
                if self._running:
                    logger.error(f"Error in monitor loop: {e}")

    def _expected_ranks_for_phase(self, phase: str) -> List[int]:
        """Expected ACK senders (manager-side rank keys, i.e., old ranks)."""
        if self._current_reconfig is None:
            return []
        survivor_ranks = self._current_reconfig.survivor_ranks
        if phase == AckPhase.REPAIR_READY.value and self._current_reconfig.repair_participants:
            new_to_old = {v: k for k, v in self._current_reconfig.rank_map.items()}
            return [
                new_to_old[n] for n in self._current_reconfig.repair_participants
                if n in new_to_old
            ]
        return survivor_ranks

    def _missing_ack_ranks(self, phase: str) -> List[int]:
        """Ranks still missing ACK for a phase."""
        missing = []
        for rank in self._expected_ranks_for_phase(phase):
            agent = self._agents.get(rank)
            if agent is None or not agent.connected:
                missing.append(rank)
                continue
            if phase not in agent.ack_received:
                missing.append(rank)
        return missing

    def _missing_ack_diagnostics(self, phase: str, missing: List[int]) -> List[Dict[str, object]]:
        """Best-effort per-rank diagnostics for missing ACK troubleshooting."""
        now = time.time()
        diagnostics: List[Dict[str, object]] = []
        for rank in missing:
            agent = self._agents.get(rank)
            if agent is None:
                diagnostics.append(
                    {"rank": rank, "present": False, "connected": False, "ack_seen": False}
                )
                continue
            diagnostics.append(
                {
                    "rank": rank,
                    "present": True,
                    "connected": agent.connected,
                    "trainer_alive": agent.trainer_alive,
                    "trainer_pid": agent.trainer_pid,
                    "heartbeat_age_s": round(now - agent.last_heartbeat, 2),
                    "ack_seen": phase in agent.ack_received,
                    "known_ack_phases": sorted(list(agent.ack_received.keys())),
                }
            )
        return diagnostics

    def _check_waiting_degraded_progress(self) -> None:
        """Timeout+resend guard for WAITING_DEGRADED to avoid permanent hangs."""
        now = time.time()
        missing: List[int] = []
        should_resend = False
        timed_out = False
        with self._lock:
            if self.state != ManagerState.WAITING_DEGRADED or self._current_reconfig is None:
                return
            if self._waiting_degraded_started_at is None:
                self._waiting_degraded_started_at = now
            missing = self._missing_ack_ranks(AckPhase.DEGRADED_READY.value)
            if not missing:
                return
            should_resend = (now - self._last_degraded_broadcast_at) >= self.reconfig_resend_interval
            timed_out = (now - self._waiting_degraded_started_at) >= self.phase_ack_timeout

        if should_resend:
            diag = self._missing_ack_diagnostics(AckPhase.DEGRADED_READY.value, missing)
            logger.warning(
                "WAITING_DEGRADED epoch=%s missing ACK ranks=%s details=%s; resending DEGRADE_ONLY",
                self._reconfig_epoch, missing, diag,
            )
            self._broadcast_reconfig_seamless(missing, ReconfigMode.DEGRADE_ONLY)
            with self._lock:
                self._last_degraded_broadcast_at = time.time()

        if timed_out:
            diag = self._missing_ack_diagnostics(AckPhase.DEGRADED_READY.value, missing)
            logger.error(
                "WAITING_DEGRADED timeout epoch=%s after %.1fs; still missing ACK ranks=%s details=%s",
                self._reconfig_epoch, self.phase_ack_timeout, missing, diag,
            )
            with self._lock:
                self._waiting_degraded_started_at = time.time()
    
    def _detect_dead_ranks(self) -> Set[int]:
        """Detect ranks that have timed out."""
        now = time.time()
        dead = set()
        
        with self._lock:
            for rank, agent in self._agents.items():
                if rank < 0:  # Skip temp ranks
                    continue
                if not agent.connected:
                    dead.add(rank)
                elif now - agent.last_heartbeat > self.heartbeat_timeout:
                    logger.warning(
                        f"Rank {rank} heartbeat timeout: last={agent.last_heartbeat}, "
                        f"elapsed={now - agent.last_heartbeat:.1f}s"
                    )
                    dead.add(rank)
        
        return dead
    
    def _trigger_failure_detection(self, dead_ranks: Set[int]) -> None:
        """Trigger failure detection and reconfiguration.
        
        Suppress during transient reconfig phases. In DEGRADED_RUNNING we do
        not start a new reconfig.
        """
        with self._lock:
            if self._is_reconfig_transient_state():
                logger.warning(
                    f"Reconfig in progress (state={self.state.value}), "
                    f"ignoring dead ranks: {dead_ranks}"
                )
                return
            if self.state == ManagerState.DEGRADED_RUNNING:
                logger.warning(
                    f"Ignoring failure during DEGRADED_RUNNING: {dead_ranks}"
                )
                return

            real_dead = {r for r in dead_ranks if r >= 0}
            if not real_dead:
                return
            logger.warning(f"Failure detected! Dead ranks: {real_dead}")
        
        if self.on_failure_callback:
            try:
                self.on_failure_callback(real_dead)
            except Exception as e:
                logger.error(f"Failure callback error: {e}")
        
        # Start two-phase seamless reconfiguration (degrade first)
        self._start_seamless_degrade(real_dead)
    
    # ------------------------------------------------------------------
    # Seamless two-phase failover: DEGRADE_ONLY -> repair -> MERGE_COMMIT
    # ------------------------------------------------------------------

    def _start_seamless_degrade(self, dead_ranks: Set[int]) -> None:
        """Phase-A of seamless failover: broadcast DEGRADE_ONLY."""
        with self._lock:
            self.state = ManagerState.RECONFIGURING
            self._reconfig_epoch += 1
            total_mb = self._total_microbatches
            if total_mb is None and getattr(self._topo_calculator.current_topology, "microbatch_allocation", None):
                total_mb = sum(self._topo_calculator.current_topology.microbatch_allocation) or None
            kwargs: Dict = {"dead_ranks": dead_ranks}
            if total_mb is not None:
                kwargs["total_microbatches"] = total_mb
            self._current_reconfig = self._topo_calculator.calculate_new_topology(**kwargs)
            self._degraded_dead_ranks = set(dead_ranks)
            for agent in self._agents.values():
                agent.ack_received.clear()
            all_ranks = [r for r in self._agents.keys() if r >= 0]
            survivor_ranks = [r for r in all_ranks if r not in dead_ranks]
        plan = self._current_reconfig
        old_ws = plan.old_world_size
        old_plan_stages = getattr(plan, "old_pipeline_stages", None)
        old_stages = (
            old_plan_stages
            if old_plan_stages is not None
            else ([plan.old_pp_size] * max(1, plan.old_dp_size) if plan.old_pp_size and plan.old_dp_size else None)
        )
        new_topo = plan.new_topology
        new_stages = new_topo.pipeline_stages or [new_topo.pp_size] * max(1, new_topo.dp_size)
        in_new = set(int(k) for k in plan.rank_map.keys()) if plan.rank_map else set()
        excluded = [r for r in survivor_ranks if r not in in_new]
        logger.info(
            "[Topology] BEFORE recovery: world_size=%s, pipeline_stages=%s (old_pp=%s old_dp=%s); "
            "AFTER recovery: world_size=%s, pipeline_stages=%s, rank_map=%s; "
            "survivor_ranks=%s, excluded_from_new_topo=%s",
            old_ws, old_stages, plan.old_pp_size, plan.old_dp_size,
            new_topo.world_size, new_stages, plan.rank_map,
            survivor_ranks, excluded,
        )
        logger.info(
            f"Starting seamless degrade epoch={self._reconfig_epoch}: "
            f"dead={dead_ranks}, survivors={survivor_ranks}"
        )
        self._broadcast_reconfig_seamless(all_ranks, ReconfigMode.DEGRADE_ONLY)

        with self._lock:
            self.state = ManagerState.WAITING_DEGRADED
            self._waiting_degraded_started_at = time.time()
            self._last_degraded_broadcast_at = self._waiting_degraded_started_at

    def _start_merge_commit(self) -> None:
        """Phase-B: broadcast lightweight MERGE_COMMIT (epoch+mode only; plan already sent in DEGRADE_ONLY)."""
        with self._lock:
            for agent in self._agents.values():
                agent.ack_received.pop(AckPhase.MERGE_DONE.value, None)
            all_ranks = [r for r in self._agents.keys()
                         if r >= 0 and r not in self._degraded_dead_ranks]
        logger.info(f"Starting MERGE_COMMIT for epoch={self._reconfig_epoch}")
        self._broadcast_merge_commit_light(all_ranks)
        with self._lock:
            self.state = ManagerState.WAITING_MERGE_COMMIT

    def _broadcast_merge_commit_light(self, target_ranks: List[int]) -> None:
        """Send MERGE_COMMIT with epoch+mode only; agents use cached plan from DEGRADE_ONLY."""
        msg = ReconfigMessage(epoch=self._reconfig_epoch, mode=ReconfigMode.MERGE_COMMIT.value)
        data = encode_message(msg)
        with self._lock:
            for rank in target_ranks:
                if rank in self._agents and self._agents[rank].connected:
                    try:
                        if not self._send_bytes_with_retry(self._agents[rank].socket, data):
                            logger.error(f"Failed to send MERGE_COMMIT to rank {rank}: send retry exhausted")
                    except Exception as e:
                        logger.error(f"Failed to send MERGE_COMMIT to rank {rank}: {e}")

    def _broadcast_reconfig_seamless(
        self, target_ranks: List[int], mode: ReconfigMode,
    ) -> None:
        """Broadcast RECONFIG with mode for seamless failover (epoch in msg)."""
        plan = self._current_reconfig
        from .topology_calculator import reconfig_plan_to_route_plan_dict
        route_plan_dict = reconfig_plan_to_route_plan_dict(
            plan, topo_id=f"reconfig_{self._reconfig_epoch}"
        )
        msg = ReconfigMessage(
            epoch=self._reconfig_epoch,
            dead_ranks=list(plan.dead_ranks),
            new_world_size=plan.new_topology.world_size,
            rank_map={str(k): v for k, v in plan.rank_map.items()},
            master_addr=plan.master_addr,
            master_port=plan.master_port,
            pp_size=plan.new_topology.pp_size,
            dp_size=plan.new_topology.dp_size,
            pipeline_stages=plan.new_topology.pipeline_stages or None,
            microbatch_allocation=plan.new_topology.microbatch_allocation or None,
            old_pp_size=plan.old_pp_size,
            old_dp_size=plan.old_dp_size,
            old_pipeline_stages=plan.old_pipeline_stages,
            mode=mode.value,
            repair_participants=plan.repair_participants,
            repair_type=plan.repair_type,
            route_plan=route_plan_dict,
        )
        data = encode_message(msg)
        with self._lock:
            for rank in target_ranks:
                if rank in self._agents and self._agents[rank].connected:
                    try:
                        if not self._send_bytes_with_retry(self._agents[rank].socket, data):
                            logger.error(
                                f"Failed to send RECONFIG({mode.value}) to rank {rank}: send retry exhausted"
                            )
                    except Exception as e:
                        logger.error(f"Failed to send RECONFIG({mode.value}) to rank {rank}: {e}")

    def _check_ack_completion(self, phase: str) -> None:
        """Check if all expected ranks have ACKed a phase."""
        if self._current_reconfig is None:
            return
        expected_ranks = self._expected_ranks_for_phase(phase)

        all_acked = True
        all_success = True
        missing_ranks = []
        for rank in expected_ranks:
            if rank not in self._agents or phase not in self._agents[rank].ack_received:
                all_acked = False
                missing_ranks.append(rank)
                continue
            if not self._agents[rank].ack_received[phase]:
                logger.error(f"Rank {rank} failed phase {phase}")
                all_success = False

        if all_acked:
            if not all_success:
                logger.error(
                    f"Phase {phase} has failed ACK(s); keeping state={self.state.value}"
                )
                return
            self._on_phase_complete(phase)
    
    def _on_phase_complete(self, phase: str) -> None:
        """Handle completion of a reconfiguration phase."""
        if phase == AckPhase.DEGRADED_READY.value:
            with self._lock:
                self._close_and_remove_agents(self._degraded_dead_ranks)
                self.expected_world_size = self._current_reconfig.new_topology.world_size
                self._topo_calculator = TopologyCalculator(
                    current_topology=self._current_reconfig.new_topology,
                    master_addr=self._current_reconfig.master_addr,
                    base_port=self._current_reconfig.master_port,
                )
                self.state = ManagerState.DEGRADED_RUNNING
                self._waiting_degraded_started_at = None
            # When repair_participants is empty (e.g. shrink-only), no one will send REPAIR_READY; trigger merge directly.
            if not self._current_reconfig.repair_participants:
                logger.info("Repair empty for epoch=%s; triggering MERGE_COMMIT directly", self._reconfig_epoch)
                self._start_merge_commit()
        elif phase == AckPhase.REPAIR_READY.value:
            # MERGE_COMMIT is triggered only by ACK (Agent sends REPAIR_READY after trainer writes repair_ready).
            logger.info(f"Repair ready for epoch={self._reconfig_epoch}")
            with self._lock:
                if self.state != ManagerState.DEGRADED_RUNNING:
                    logger.warning(
                        f"Ignoring REPAIR_READY in state={self.state.value}, "
                        f"epoch={self._reconfig_epoch}"
                    )
                    return
            self._start_merge_commit()
        elif phase == AckPhase.MERGE_DONE.value:
            self._finalize_reconfig()

    def _close_and_remove_agents(self, ranks: Set[int]) -> None:
        """Close sockets and remove agents for given ranks (and temp ranks < 0). Caller holds _lock."""
        for rank in list(self._agents.keys()):
            if rank in ranks or rank < 0:
                try:
                    self._agents[rank].socket.close()
                except Exception as e:
                    logger.debug(f"Failed to close socket for rank {rank}: {e}")
                del self._agents[rank]

    def _finalize_reconfig(self) -> None:
        """Cleanup after MERGE_DONE."""
        if self._current_reconfig:
            self._topo_calculator = TopologyCalculator(
                current_topology=self._current_reconfig.new_topology,
                master_addr=self._current_reconfig.master_addr,
                base_port=self._current_reconfig.master_port,
            )
            self.expected_world_size = self._current_reconfig.new_topology.world_size
        with self._lock:
            self._close_and_remove_agents(
                self._current_reconfig.dead_ranks if self._current_reconfig else set()
            )
        self._current_reconfig = None
        self._degraded_dead_ranks = set()
        self.state = ManagerState.RUNNING

    def get_status(self) -> Dict:
        """Get current manager status."""
        with self._lock:
            return {
                "state": self.state.value,
                "expected_world_size": self.expected_world_size,
                "connected_agents": len([a for a in self._agents.values() if a.connected and a.rank >= 0]),
                "reconfig_epoch": self._reconfig_epoch,
                "degraded_dead_ranks": list(self._degraded_dead_ranks),
                "agents": {
                    rank: {
                        "ip": agent.ip,
                        "connected": agent.connected,
                        "trainer_alive": agent.trainer_alive,
                        "last_heartbeat": agent.last_heartbeat,
                    }
                    for rank, agent in self._agents.items() if rank >= 0
                },
            }
    
    def inject_failure(self, rank: int) -> None:
        """Inject a simulated failure for testing.
        
        Args:
            rank: Rank to simulate failure for
        """
        logger.warning(f"Injecting simulated failure for rank {rank}")
        self._trigger_failure_detection({rank})


def run_manager(
    world_size: int,
    pp_size: int = 1,
    dp_size: int = 1,
    host: str = "0.0.0.0",
    port: int = 29600,
    heartbeat_timeout: float = 30.0,
    master_addr: str = "localhost",
    master_port: int = 29500,
    total_microbatches: Optional[int] = None,
) -> FaultToleranceManager:
    """Create and start a fault tolerance manager.
    
    Args:
        world_size: Expected number of agents
        pp_size: Pipeline parallel size
        dp_size: Data parallel size
        host: Host to bind to
        port: Port to listen on
        heartbeat_timeout: Heartbeat timeout in seconds
        master_addr: Master address for trainers
        master_port: Base master port for trainers
        total_microbatches: Total microbatches (from trainer); used for reconfig allocation.
    
    Returns:
        Running FaultToleranceManager instance
    """
    topology = TopologyConfig(
        world_size=world_size,
        pp_size=pp_size,
        dp_size=dp_size,
    )
    
    manager = FaultToleranceManager(
        expected_world_size=world_size,
        topology=topology,
        heartbeat_timeout=heartbeat_timeout,
        master_addr=master_addr,
        master_port=master_port,
        total_microbatches=total_microbatches,
    )
    
    manager.start_server(host=host, port=port)
    return manager


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fault Tolerance Manager")
    parser.add_argument("--world-size", type=int, required=True, help="Expected world size")
    parser.add_argument("--pp-size", type=int, default=1, help="Pipeline parallel size")
    parser.add_argument("--dp-size", type=int, default=1, help="Data parallel size")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind")
    parser.add_argument("--port", type=int, default=29600, help="Port to listen")
    parser.add_argument("--heartbeat-timeout", type=float, default=30.0, help="Heartbeat timeout")
    parser.add_argument("--master-addr", type=str, default="localhost", help="Master address")
    parser.add_argument("--master-port", type=int, default=29500, help="Master port")
    parser.add_argument("--num-microbatches", type=int, default=None, help="Total microbatches for reconfig")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    manager = run_manager(
        world_size=args.world_size,
        pp_size=args.pp_size,
        dp_size=args.dp_size,
        host=args.host,
        port=args.port,
        heartbeat_timeout=args.heartbeat_timeout,
        master_addr=args.master_addr,
        master_port=args.master_port,
        total_microbatches=args.num_microbatches,
    )
    
    print(f"Manager started. Waiting for {args.world_size} agents...")
    manager.wait_for_all_agents()
    
    try:
        while manager.state != ManagerState.SHUTDOWN:
            time.sleep(1)
            status = manager.get_status()
            print(f"Status: {status['state']}, agents: {status['connected_agents']}")
    except KeyboardInterrupt:
        print("\nShutting down...")
        manager.shutdown()

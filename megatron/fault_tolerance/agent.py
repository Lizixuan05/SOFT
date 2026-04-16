"""Local Agent for Manager-Agent-Trainer fault tolerance architecture.

The Agent is responsible for:
1. Connecting to the Manager and sending heartbeats
2. Starting and monitoring the local Trainer subprocess
3. Receiving reconfiguration instructions from Manager
4. Communicating with Trainer via signals and files
"""

import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Callable, Dict, List, Optional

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
from .ipc import (
    FT_AGENT_ENDPOINT_ENV,
    JsonlUnixServer,
    default_agent_socket_path,
)
logger = logging.getLogger(__name__)


def _trainer_env(rank: int, local_rank: int, world_size: int, master_addr: str, master_port: int) -> Dict[str, str]:
    """Build environment dict for trainer subprocess."""
    env = os.environ.copy()
    env["RANK"] = str(rank)
    env["LOCAL_RANK"] = str(local_rank)
    env["WORLD_SIZE"] = str(world_size)
    env["MASTER_ADDR"] = master_addr
    env["MASTER_PORT"] = str(master_port)
    return env


class AgentState(str, Enum):
    """State machine for the agent."""
    CONNECTING = "CONNECTING"
    RUNNING = "RUNNING"
    WAITING_TRAINER_PREPARED = "WAITING_TRAINER_PREPARED"
    SHUTDOWN = "SHUTDOWN"
    # --- seamless failover ---
    WAITING_TRAINER_DEGRADED = "WAITING_TRAINER_DEGRADED"
    DEGRADED_RUNNING = "DEGRADED_RUNNING"
    WAITING_TRAINER_MERGE = "WAITING_TRAINER_MERGE"


@dataclass
class TrainerConfig:
    """Configuration for launching trainer subprocess."""
    script_path: str = ""
    script_args: List[str] = field(default_factory=list)
    python_executable: str = sys.executable
    working_dir: Optional[str] = None
    env_overrides: Dict[str, str] = field(default_factory=dict)


class FaultToleranceAgent:
    """Local agent for fault-tolerant distributed training.
    
    This class manages:
    - Connection to the central Manager
    - Heartbeat sending
    - Trainer subprocess lifecycle
    - Reconfiguration coordination
    """
    
    def __init__(
        self,
        rank: int,
        local_rank: int,
        world_size: int,
        manager_addr: str,
        manager_port: int,
        master_addr: str,
        master_port: int,
        heartbeat_interval: float = 15.0,
    ):
        """Initialize the agent.
        
        Args:
            rank: Global rank of this agent
            local_rank: Local rank on this node
            world_size: Total world size
            manager_addr: Address of the fault tolerance manager
            manager_port: Port of the fault tolerance manager
            master_addr: Master address for distributed training
            master_port: Master port for distributed training
            heartbeat_interval: Interval between heartbeats in seconds
        """
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.manager_addr = manager_addr
        self.manager_port = manager_port
        self.master_addr = master_addr
        self.master_port = master_port
        self.heartbeat_interval = heartbeat_interval
        
        # State
        self.state = AgentState.CONNECTING
        self._lock = threading.RLock()
        self._running = False
        self._current_reconfig: Optional[ReconfigMessage] = None
        self._reconfig_epoch = 0
        self._trainer_status_rank = rank
        self._ack_resend_lock = threading.Lock()
        self._ack_resend_phase: Optional[str] = None
        self._ack_resend_epoch = -1
        self._ack_resend_success = True
        self._ack_resend_error = ""
        self._ack_resend_thread: Optional[threading.Thread] = None
        
        # Manager connection
        self._manager_socket: Optional[socket.socket] = None
        self._recv_buffer = MessageBuffer()
        
        # Trainer subprocess
        self._trainer_process: Optional[subprocess.Popen] = None

        # Local Agent <-> Trainer IPC (Unix socket, JSON-line)
        self._ipc_server: Optional[JsonlUnixServer] = None
        self._ipc_endpoint = f"unix://{default_agent_socket_path(rank)}"
        self._trainer_status_cv = threading.Condition()
        self._trainer_status_by_epoch: Dict[int, Dict[str, object]] = {}
        self._last_trainer_status: Optional[Dict[str, object]] = None

        # Threads
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._recv_thread: Optional[threading.Thread] = None
        self._monitor_thread: Optional[threading.Thread] = None

    def _on_trainer_ipc_message(self, msg: Dict[str, object]) -> None:
        """Handle messages from trainer over IPC."""
        msg_type = str(msg.get("type", "") or "")
        if msg_type != "TRAINER_STATUS":
            logger.debug("IPC: ignoring unknown trainer msg: %s", msg_type)
            return
        try:
            epoch = int(msg.get("epoch", -1))
        except Exception:
            epoch = -1
        with self._trainer_status_cv:
            self._last_trainer_status = dict(msg)
            if epoch >= 0:
                self._trainer_status_by_epoch[epoch] = dict(msg)
            self._trainer_status_cv.notify_all()
    
    def connect_to_manager(self, timeout: float = 60.0) -> bool:
        start = time.time()
        while time.time() - start < timeout:
            try:
                self._manager_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self._manager_socket.settimeout(5.0)
                self._manager_socket.connect((self.manager_addr, self.manager_port))
                self._manager_socket.setblocking(False)
                
                # Send HELLO
                hostname = socket.gethostname()
                ip = self._get_local_ip()
                
                hello = HelloMessage(
                    rank=self.rank,
                    ip=ip,
                    hostname=hostname,
                    local_rank=self.local_rank,
                    pid=os.getpid(),
                )
                self._send_message(hello)
                
                logger.info(f"Connected to manager at {self.manager_addr}:{self.manager_port}")
                return True
                
            except Exception as e:
                logger.warning(f"Failed to connect to manager: {e}, retrying...")
                if self._manager_socket:
                    self._manager_socket.close()
                    self._manager_socket = None
                time.sleep(1.0)
        
        logger.error(f"Failed to connect to manager after {timeout}s")
        return False
    
    def _get_local_ip(self) -> str:
        """Get the local IP address."""
        try:
            # Connect to manager to determine which interface to use
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((self.manager_addr, self.manager_port))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"
    
    def start_trainer(self, config: TrainerConfig) -> bool:
        env = _trainer_env(
            self.rank, self.local_rank, self.world_size,
            self.master_addr, self.master_port,
        )
        env.update(config.env_overrides)
        
        # Mark agent state for trainer
        env["FAULT_TOLERANCE_AGENT_RANK"] = str(self.rank)
        env[FT_AGENT_ENDPOINT_ENV] = self._ipc_endpoint
        
        # Build command
        cmd = [config.python_executable, config.script_path] + config.script_args
        
        logger.info(f"Starting trainer: {' '.join(cmd)}")
        logger.debug(f"Trainer environment: RANK={env.get('RANK')}, WORLD_SIZE={env.get('WORLD_SIZE')}")
        
        try:
            self._trainer_process = subprocess.Popen(
                cmd,
                env=env,
                cwd=config.working_dir,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
            )
            
            # Start output forwarding thread
            output_thread = threading.Thread(
                target=self._forward_trainer_output,
                daemon=True,
            )
            output_thread.start()
            
            logger.info(f"Trainer started with PID {self._trainer_process.pid}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start trainer: {e}")
            return False
    
    def _forward_trainer_output(self) -> None:
        """Forward trainer stdout/stderr to agent's logger.
        Use _trainer_status_rank so [Trainer X] = process that started as rank X; matches rank= in FT Trace (dist.get_rank() after reinit).
        """
        if self._trainer_process is None or self._trainer_process.stdout is None:
            return
        try:
            for line in self._trainer_process.stdout:
                logger.info("[Trainer %s] %s", self._trainer_status_rank, line.rstrip())
        except Exception:
            pass
    
    def start(self, trainer_config: TrainerConfig) -> None:
        # Connect to manager
        if not self.connect_to_manager():
            raise RuntimeError("Failed to connect to manager")

        # Start local IPC server before trainer boot so trainer can connect back.
        self._ipc_server = JsonlUnixServer(
            path=default_agent_socket_path(self.rank),
            on_message=self._on_trainer_ipc_message,
        )
        self._ipc_server.start()
        
        # Start trainer
        if not self.start_trainer(trainer_config):
            raise RuntimeError("Failed to start trainer")
        
        # Start background threads
        self._running = True
        self.state = AgentState.RUNNING
        
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._recv_thread = threading.Thread(target=self._recv_loop, daemon=True)
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        
        self._heartbeat_thread.start()
        self._recv_thread.start()
        self._monitor_thread.start()
        
        logger.info(f"Agent {self.rank} started")
    
    def shutdown(self) -> None:
        """Shutdown the agent and trainer."""
        self._running = False
        self.state = AgentState.SHUTDOWN
        
        # Terminate trainer if still running
        if self._trainer_process is not None:
            try:
                self._trainer_process.terminate()
                self._trainer_process.wait(timeout=5.0)
            except Exception:
                self._trainer_process.kill()
        
        # Close manager connection
        if self._manager_socket:
            try:
                self._manager_socket.close()
            except Exception:
                pass

        # Close IPC server
        if self._ipc_server:
            try:
                self._ipc_server.close()
            except Exception:
                pass
            self._ipc_server = None
        
        logger.info(f"Agent {self.rank} shutdown complete")
    
    def wait(self) -> int:
        """Wait for trainer to exit.
        
        Returns:
            Trainer exit code
        """
        if self._trainer_process is None:
            return -1
        
        try:
            return self._trainer_process.wait()
        except Exception:
            return -1
    
    def _send_message(self, msg) -> bool:
        """Send a message to the manager."""
        if self._manager_socket is None:
            return False
        
        try:
            data = encode_message(msg)
            return self._send_bytes_with_retry(data)
        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            return False

    def _send_bytes_with_retry(
        self, data: bytes, max_blocking_retries: int = 20, retry_sleep_s: float = 0.01,
    ) -> bool:
        """Reliable send on non-blocking socket with explicit BlockingIOError retries."""
        sock = self._manager_socket
        if sock is None:
            return False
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
                    logger.error("Send blocked too long; giving up after %s retries", blocked_retries)
                    return False
                time.sleep(retry_sleep_s)
            except InterruptedError:
                continue
        return True
    
    def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to manager."""
        while self._running:
            try:
                trainer_alive = (
                    self._trainer_process is not None and
                    self._trainer_process.poll() is None
                )
                trainer_pid = self._trainer_process.pid if self._trainer_process else 0
                
                hb = HeartbeatMessage(
                    rank=self.rank,
                    trainer_alive=trainer_alive,
                    trainer_pid=trainer_pid,
                )
                
                if not self._send_message(hb):
                    logger.warning("Failed to send heartbeat")
                
                time.sleep(self.heartbeat_interval)
                
            except Exception as e:
                if self._running:
                    logger.error(f"Error in heartbeat loop: {e}")
                    time.sleep(1.0)
    
    def _recv_loop(self) -> None:
        """Receive messages from manager."""
        while self._running:
            try:
                if self._manager_socket is None:
                    time.sleep(0.1)
                    continue
                
                # Non-blocking receive
                try:
                    data = self._manager_socket.recv(4096)
                    if not data:
                        logger.error("Manager connection closed")
                        self._running = False
                        break
                    
                    self._recv_buffer.feed(data)
                    messages = self._recv_buffer.get_messages()
                    
                    for msg in messages:
                        self._handle_message(msg)
                        
                except BlockingIOError:
                    time.sleep(0.1)
                    
            except Exception as e:
                if self._running:
                    logger.error(f"Error in recv loop: {e}")
                    time.sleep(0.1)
    
    def _handle_message(self, msg) -> None:
        """Handle a message from manager."""
        if isinstance(msg, ReconfigMessage):
            self._handle_reconfig(msg)
        else:
            logger.warning(f"Unknown message type: {type(msg)}")
    
    def _handle_reconfig(self, msg: ReconfigMessage) -> None:
        """Handle RECONFIG message from manager — route by mode."""
        mode = msg.mode
        self._set_ack_resend(None)

        with self._lock:
            if mode != ReconfigMode.MERGE_COMMIT.value:
                self._current_reconfig = msg
            else:
                # MERGE_COMMIT is lightweight (epoch+mode only); keep plan from DEGRADE_ONLY
                if self._current_reconfig is not None:
                    self._current_reconfig.epoch = msg.epoch
            self._reconfig_epoch = msg.epoch

        if mode == ReconfigMode.DEGRADE_ONLY.value:
            self._handle_degrade_only(msg)
        elif mode == ReconfigMode.MERGE_COMMIT.value:
            self._handle_merge_commit(msg)
        else:
            logger.error(f"Unsupported RECONFIG mode: {mode}")

    # ---- seamless failover handlers ----

    def _notify_trainer_reconfig(self, command: str, msg: ReconfigMessage) -> None:
        """Send reconfig command to trainer over IPC (no files, no SIGUSR1)."""
        server = self._ipc_server
        if server is None:
            logger.error("IPC server not running; cannot send trainer command=%s", command)
            return
        payload = {
            "type": "AGENT_COMMAND",
            "command": command,
            "epoch": int(msg.epoch),
            "reconfig": asdict(msg),
            "timestamp": time.time(),
        }
        if not server.send(payload):
            logger.error("IPC send failed command=%s epoch=%s", command, msg.epoch)

    def _handle_degrade_only(self, msg: ReconfigMessage) -> None:
        """Instruct trainer to enter degraded mode."""
        self._notify_trainer_reconfig("degrade_only", msg)
        if self.rank in msg.dead_ranks:
            logger.info(
                "[Agent rank=%s] Acting as dead rank (dead_ranks=%s); trainer will exit.",
                self.rank, getattr(msg, "dead_ranks", []),
            )
            self.state = AgentState.WAITING_TRAINER_PREPARED
            threading.Thread(target=self._wait_dead_rank_prepared_exit, daemon=True).start()
            return
        self.state = AgentState.WAITING_TRAINER_DEGRADED
        threading.Thread(target=self._wait_trainer_degraded_ready, daemon=True).start()

    def _wait_for_trainer_state(
        self,
        success_states: List[str],
        timeout: float,
        progress_interval: float = 0.0,
        on_progress: Optional[Callable[[object], None]] = None,
    ):
        """Wait on pushed trainer status events until success/error/timeout for current reconfig epoch."""
        start = time.time()
        last_progress = 0.0
        target_epoch = int(self._reconfig_epoch)
        success = set(success_states)
        while True:
            now = time.time()
            remaining = timeout - (now - start)
            if remaining <= 0:
                return None
            with self._trainer_status_cv:
                status = self._trainer_status_by_epoch.get(target_epoch) or self._last_trainer_status
                if status:
                    state = str(status.get("state", "") or "")
                    epoch = int(status.get("epoch", -1) or -1)
                    if epoch == target_epoch and (state in success or state == "error"):
                        return status
                wait_s = min(0.5, max(0.05, remaining))
                self._trainer_status_cv.wait(timeout=wait_s)
                status = self._trainer_status_by_epoch.get(target_epoch) or self._last_trainer_status

            now = time.time()
            if progress_interval > 0.0 and on_progress and (now - last_progress) >= progress_interval:
                on_progress(status)
                last_progress = now

    def _trainer_status_snapshot(self) -> Dict[str, object]:
        """Best-effort last trainer status snapshot for diagnostics."""
        with self._trainer_status_cv:
            return dict(self._last_trainer_status or {})

    def _normalized_rank_list(self, ranks: Optional[List[int]]) -> List[int]:
        """Normalize rank-like values to ints and drop malformed entries."""
        normalized = []
        for rank in ranks or []:
            try:
                normalized.append(int(rank))
            except (TypeError, ValueError):
                logger.warning(f"Skip malformed rank value in list: {rank!r}")
        return normalized

    def _wait_trainer_degraded_ready(self, timeout: float = 120.0) -> None:
        """Wait for trainer to report degraded_ready, then wait for repair_ready (stage-1 is trainer-coordinated)."""
        status = self._wait_for_trainer_state(
            success_states=["degraded_ready", "donor_migration_done", "repair_ready"],
            timeout=timeout,
            progress_interval=5.0,
        )
        if status is None:
            self._send_ack(AckPhase.DEGRADED_READY, False, "Timeout")
            return
        if str(status.get("state")) == "error":
            self._send_ack(AckPhase.DEGRADED_READY, False, str(status.get("error", "")))
            return

        self._send_ack(AckPhase.DEGRADED_READY, True, arm_resend=True)
        self._apply_rank_update()
        self.state = AgentState.DEGRADED_RUNNING
        if str(status.get("state")) == "repair_ready":
            self._send_ack(AckPhase.REPAIR_READY, True, arm_resend=True)
            return

        # Only repair participants can ever see repair_ready; donors skip this wait.
        repair = self._normalized_rank_list(
            self._current_reconfig.repair_participants if self._current_reconfig else []
        )
        if self.rank in repair:
            threading.Thread(target=self._wait_trainer_repair_ready, daemon=True).start()

    def _wait_trainer_repair_ready(self, timeout: float = 3600.0) -> None:
        """Wait for trainer to report repair_ready and ACK manager."""
        status = self._wait_for_trainer_state(
            success_states=["repair_ready"],
            timeout=timeout,
            progress_interval=10.0,
        )
        if status is None:
            self._send_ack(AckPhase.REPAIR_READY, False, "Timeout")
            return
        if str(status.get("state")) == "error":
            self._send_ack(AckPhase.REPAIR_READY, False, str(status.get("error", "")))
            return
        self._send_ack(AckPhase.REPAIR_READY, True, arm_resend=True)

    def _handle_merge_commit(self, msg: ReconfigMessage) -> None:
        """Instruct trainer to execute merge commit at step boundary (uses cached full plan from DEGRADE_ONLY)."""
        if self._current_reconfig is None:
            logger.error("MERGE_COMMIT received but no cached plan (DEGRADE_ONLY missing?)")
            return
        self._apply_rank_update()
        self._notify_trainer_reconfig("merge_commit", self._current_reconfig)
        self.state = AgentState.WAITING_TRAINER_MERGE
        threading.Thread(target=self._wait_trainer_merge_done, daemon=True).start()

    def _wait_trainer_merge_done(self, timeout: float = 300.0) -> None:
        """Wait for trainer to report merge_done (or running for backward compat)."""
        orig_rank = getattr(self, "_trainer_status_rank", self.rank)
        status = self._wait_for_trainer_state(
            success_states=["merge_done", "running"],
            timeout=timeout,
            progress_interval=5.0,
        )
        if status is None:
            logger.error("[Merge Wait] agent orig_rank=%s timeout waiting merge_done", orig_rank)
            self._send_ack(AckPhase.MERGE_DONE, False, "Timeout")
            return
        if str(status.get("state")) == "error":
            self._send_ack(AckPhase.MERGE_DONE, False, str(status.get("error", "")))
            return
        self._send_ack(AckPhase.MERGE_DONE, True, arm_resend=True)
        self.state = AgentState.RUNNING
        self._current_reconfig = None
        threading.Thread(target=self._delayed_clear_ack_resend, args=(5.0,), daemon=True).start()

    def _apply_rank_update(self) -> None:
        """Apply rank/world updates from current reconfig message.
        Use _trainer_status_rank (original rank) for rank_map lookup so we do not
        double-apply: after DEGRADED_READY we set self.rank=2 for Agent 3; if we
        used self.rank here, MERGE_COMMIT would map 2->1 and break status file read.
        """
        if self._current_reconfig is None:
            return
        orig_rank = self._trainer_status_rank
        rank_map = self._current_reconfig.rank_map
        new_rank = rank_map.get(str(orig_rank))
        if new_rank is not None and new_rank != self.rank:
            self.rank = new_rank
        self.world_size = self._current_reconfig.new_world_size
        self.master_addr = self._current_reconfig.master_addr
        self.master_port = self._current_reconfig.master_port

    def _read_trainer_status_any(self):
        """Backward-compat stub: status is now event-driven via IPC."""
        with self._trainer_status_cv:
            return dict(self._last_trainer_status or {}) or None

    def _wait_dead_rank_prepared_exit(self, timeout: float = 60.0) -> None:
        """Wait dead rank trainer to reach prepared state and exit."""
        status = self._wait_for_trainer_state(
            success_states=["prepared"],
            timeout=timeout,
            progress_interval=5.0,
        )
        if status is None:
            logger.error("Timeout waiting dead rank %s to prepare exit", self.rank)
            return
        if str(status.get("state")) == "prepared":
            logger.warning(
                "Dead rank %s prepared for exit (epoch=%s)", self.rank, self._reconfig_epoch
            )
            return
        if str(status.get("state")) == "error":
            logger.error("Dead rank trainer error: %s", status.get("error", ""))
            return
    
    def _send_ack(
        self, phase: AckPhase, success: bool, error: str = "", arm_resend: bool = False,
    ) -> None:
        """Send ACK message to manager."""
        ack = AckMessage(
            rank=self.rank,
            phase=phase.value,
            epoch=self._reconfig_epoch,
            success=success,
            error=error,
        )
        sent = self._send_message(ack)
        if not sent:
            logger.error(
                "ACK send failed rank=%s phase=%s epoch=%s",
                self.rank, phase.value, self._reconfig_epoch,
            )
        if arm_resend and success and sent:
            self._set_ack_resend(phase, success=True, error="")
        elif not success:
            self._set_ack_resend(None)

    def _set_ack_resend(
        self, phase: Optional[AckPhase], success: bool = True, error: str = "",
    ) -> None:
        """Start/stop periodic ACK resend until phase changes."""
        with self._ack_resend_lock:
            if phase is None:
                self._ack_resend_phase = None
                return
            self._ack_resend_phase = phase.value
            self._ack_resend_epoch = self._reconfig_epoch
            self._ack_resend_success = success
            self._ack_resend_error = error
            if self._ack_resend_thread is None or not self._ack_resend_thread.is_alive():
                self._ack_resend_thread = threading.Thread(
                    target=self._ack_resend_loop, daemon=True
                )
                self._ack_resend_thread.start()

    def _ack_resend_loop(self, interval_s: float = 1.0) -> None:
        """Periodically resend latest ACK for reliability."""
        while self._running:
            time.sleep(interval_s)
            with self._ack_resend_lock:
                phase = self._ack_resend_phase
                epoch = self._ack_resend_epoch
                success = self._ack_resend_success
                error = self._ack_resend_error
            if phase is None:
                return
            if epoch != self._reconfig_epoch:
                self._set_ack_resend(None)
                return
            ack = AckMessage(
                rank=self.rank,
                phase=phase,
                epoch=epoch,
                success=success,
                error=error,
            )
            sent = self._send_message(ack)
            if not sent:
                logger.warning("Failed to resend ACK phase=%s epoch=%s", phase, epoch)

    def _delayed_clear_ack_resend(self, delay_s: float) -> None:
        time.sleep(delay_s)
        self._set_ack_resend(None)
    
    def _monitor_loop(self) -> None:
        """Monitor trainer subprocess."""
        while self._running:
            try:
                if self._trainer_process is not None:
                    retcode = self._trainer_process.poll()
                    
                    if retcode is not None:
                        # Trainer exited
                        expected = self.state in (
                            AgentState.WAITING_TRAINER_PREPARED,
                            AgentState.WAITING_TRAINER_DEGRADED,
                            AgentState.WAITING_TRAINER_MERGE,
                        )
                        
                        logger.warning(f"Trainer exited with code {retcode}, expected={expected}")
                        
                        # Notify manager
                        exit_msg = TrainerExitMessage(
                            rank=self.rank,
                            exit_code=retcode,
                            signal=0,
                            timestamp=time.time(),
                            expected=expected,
                        )
                        self._send_message(exit_msg)
                        
                        if not expected:
                            # Unexpected exit, shutdown
                            self._running = False
                            break
                        
                        # Clear trainer reference
                        self._trainer_process = None
                
                time.sleep(0.5)
                
            except Exception as e:
                if self._running:
                    logger.error(f"Error in monitor loop: {e}")
                    time.sleep(1.0)


def run_agent(
    rank: int,
    local_rank: int,
    world_size: int,
    manager_addr: str,
    manager_port: int,
    master_addr: str,
    master_port: int,
    trainer_script: str,
    trainer_args: List[str],
    heartbeat_interval: float = 15.0,
) -> FaultToleranceAgent:
    """Create and start a fault tolerance agent.
    
    Args:
        rank: Global rank
        local_rank: Local rank
        world_size: World size
        manager_addr: Manager address
        manager_port: Manager port
        master_addr: Master address for training
        master_port: Master port for training
        trainer_script: Path to trainer script
        trainer_args: Arguments for trainer script
        heartbeat_interval: Heartbeat interval
    
    Returns:
        Running FaultToleranceAgent instance
    """
    agent = FaultToleranceAgent(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        manager_addr=manager_addr,
        manager_port=manager_port,
        master_addr=master_addr,
        master_port=master_port,
        heartbeat_interval=heartbeat_interval,
    )
    
    trainer_config = TrainerConfig(
        script_path=trainer_script,
        script_args=trainer_args,
    )
    
    agent.start(trainer_config)
    return agent


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fault Tolerance Agent")
    parser.add_argument("--rank", type=int, required=True, help="Global rank")
    parser.add_argument("--local-rank", type=int, required=True, help="Local rank")
    parser.add_argument("--world-size", type=int, required=True, help="World size")
    parser.add_argument("--manager-addr", type=str, required=True, help="Manager address")
    parser.add_argument("--manager-port", type=int, default=29600, help="Manager port")
    parser.add_argument("--master-addr", type=str, required=True, help="Master address")
    parser.add_argument("--master-port", type=int, default=29500, help="Master port")
    parser.add_argument("--trainer-script", type=str, required=True, help="Trainer script")
    parser.add_argument("--heartbeat-interval", type=float, default=15.0, help="Heartbeat interval")
    parser.add_argument("trainer_args", nargs="*", help="Trainer arguments")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    agent = run_agent(
        rank=args.rank,
        local_rank=args.local_rank,
        world_size=args.world_size,
        manager_addr=args.manager_addr,
        manager_port=args.manager_port,
        master_addr=args.master_addr,
        master_port=args.master_port,
        trainer_script=args.trainer_script,
        trainer_args=args.trainer_args,
        heartbeat_interval=args.heartbeat_interval,
    )
    
    try:
        exit_code = agent.wait()
        print(f"Trainer exited with code {exit_code}")
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        agent.shutdown()

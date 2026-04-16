import argparse
import json
import logging
import multiprocessing
import os
import socket
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Launch MAT fault-tolerant training")
    
    # Role selection
    parser.add_argument(
        "--role",
        type=str,
        choices=["all", "manager", "agent", "srun"],
        default="all",
        help="Role: all (single-node spawn), manager, agent, or srun (multi-node via srun, one process per GPU)",
    )
    
    # Topology configuration
    parser.add_argument(
        "--world-size",
        type=int,
        required=True,
        help="Total world size (number of GPUs)",
    )
    parser.add_argument(
        "--tp-size",
        type=int,
        default=1,
        help="Tensor parallel size",
    )
    parser.add_argument(
        "--pp-size",
        type=int,
        default=1,
        help="Pipeline parallel size",
    )
    parser.add_argument(
        "--dp-size",
        type=int,
        default=None,
        help="Data parallel size (default: world_size / tp / pp)",
    )
    
    # Network configuration
    parser.add_argument(
        "--manager-addr",
        type=str,
        default="localhost",
        help="Manager address",
    )
    parser.add_argument(
        "--manager-port",
        type=int,
        default=29600,
        help="Manager port",
    )
    parser.add_argument(
        "--master-addr",
        type=str,
        default="localhost",
        help="Master address for distributed training",
    )
    parser.add_argument(
        "--master-port",
        type=int,
        default=29500,
        help="Master port for distributed training",
    )
    
    # Agent configuration
    parser.add_argument(
        "--ranks",
        type=str,
        default=None,
        help="Comma-separated list of ranks to run as agents (for multi-node). "
             "Required for both agent and manager modes",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=float,
        default=15.0,
        help="Agent heartbeat interval in seconds",
    )
    parser.add_argument(
        "--heartbeat-timeout",
        type=float,
        default=30.0,
        help="Manager heartbeat timeout in seconds",
    )
    parser.add_argument(
        "--num-microbatches",
        type=int,
        default=None,
        help="Total microbatches to distribute across pipelines = global_batch_size // micro_batch_size.",
    )
    
    # Trainer configuration
    parser.add_argument(
        "--trainer-script",
        type=str,
        default="pretrain_gpt.py",
        help="Path to trainer script (required for agent and manager modes)",
    )
    parser.add_argument(
        "--trainer-args",
        type=str,
        default="",
        help="Arguments for trainer script (as a single string)",
    )
    
    # Fault injection (for testing)
    parser.add_argument(
        "--inject-failure-rank",
        type=int,
        default=None,
        help="Rank to inject failure (kill -9). Ignored if --inject-failure-schedule is set.",
    )
    parser.add_argument(
        "--inject-failure-delay",
        type=float,
        default=30.0,
        help="Delay before injecting failure (seconds). Ignored if --inject-failure-schedule is set.",
    )
    parser.add_argument(
        "--inject-failure-schedule",
        type=str,
        default=None,
        help="Multi-failure schedule: rank1:delay1,rank2:delay2,... (delays in seconds from job start). "
             "E.g. '23:200,22:320' = inject rank 23 at 200s, rank 22 at 320s.",
    )
    
    # Logging
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )
    
    args = parser.parse_args()
    
    # Calculate DP size if not provided
    if args.dp_size is None:
        args.dp_size = args.world_size // (args.tp_size * args.pp_size)
    
    # Validate topology
    if args.tp_size * args.pp_size * args.dp_size != args.world_size:
        parser.error(
            f"Topology mismatch: {args.tp_size} * {args.pp_size} * {args.dp_size} = "
            f"{args.tp_size * args.pp_size * args.dp_size} != {args.world_size}"
        )
    
    # Parse ranks for agent mode
    if args.ranks is not None:
        args.ranks = [int(r) for r in args.ranks.split(",")]

    # Parse inject-failure-schedule into [(rank, delay), ...]
    if args.inject_failure_schedule:
        args.inject_schedule = []
        for part in args.inject_failure_schedule.split(","):
            part = part.strip()
            if ":" in part:
                r, d = part.split(":", 1)
                args.inject_schedule.append((int(r.strip()), float(d.strip())))
            else:
                raise ValueError(f"Invalid schedule part '{part}', expected rank:delay")
        args.inject_schedule.sort(key=lambda x: x[1])  # by delay
    else:
        args.inject_schedule = None

    return args


def run_manager(args):
    """Run the Manager process."""
    from megatron.fault_tolerance.manager import run_manager, ManagerState
    
    logging.info(f"Starting Manager on port {args.manager_port}")
    
    manager = run_manager(
        world_size=args.world_size,
        pp_size=args.pp_size,
        dp_size=args.dp_size,
        port=args.manager_port,
        heartbeat_timeout=args.heartbeat_timeout,
        master_addr=args.master_addr,
        master_port=args.master_port,
        total_microbatches=args.num_microbatches,
    )
    
    # Wait for all agents
    if not manager.wait_for_all_agents(timeout=300.0):
        logging.error("Timeout waiting for agents")
        manager.shutdown()
        return 1
    
    logging.info(f"All {args.world_size} agents connected")
    
    # Run until shutdown
    try:
        while manager.state != ManagerState.SHUTDOWN:
            time.sleep(1.0)
            status = manager.get_status()
            if status["state"] != "RUNNING":
                pass
    except KeyboardInterrupt:
        logging.info("Manager interrupted")
    finally:
        manager.shutdown()
    
    return 0


def run_agent(rank: int, local_rank: int, args):
    """Run an Agent process."""
    from megatron.fault_tolerance.agent import run_agent, TrainerConfig
    
    logging.info(f"Starting Agent for rank {rank}, local_rank {local_rank}")
    
    # Parse trainer args and inject tp/pp so Trainer topology matches Manager
    trainer_args = args.trainer_args.split() if args.trainer_args else []
    trainer_args.extend(["--tensor-model-parallel-size", str(args.tp_size)])
    trainer_args.extend(["--pipeline-model-parallel-size", str(args.pp_size)])
    
    agent = run_agent(
        rank=rank,
        local_rank=local_rank,
        world_size=args.world_size,
        manager_addr=args.manager_addr,
        manager_port=args.manager_port,
        master_addr=args.master_addr,
        master_port=args.master_port,
        trainer_script=args.trainer_script,
        trainer_args=trainer_args,
        heartbeat_interval=args.heartbeat_interval,
    )
    
    try:
        exit_code = agent.wait()
        logging.info(f"Agent {rank}: Trainer exited with code {exit_code}")
        return exit_code
    except KeyboardInterrupt:
        logging.info(f"Agent {rank}: Interrupted")
        return 130
    finally:
        agent.shutdown()


def _start_agent_processes(ranks, args, single_node=False, gpus_per_node=8):
    """Start agent processes. Returns list of (name, Process)."""
    out = []
    for i, rank in enumerate(ranks):
        local_rank = (rank % gpus_per_node) if single_node else i
        p = multiprocessing.Process(target=run_agent, args=(rank, local_rank, args))
        p.start()
        out.append((f"agent_{rank}", p))
    return out


def _admin_sock_path(manager_port: int) -> str:
    return os.environ.get("FT_MANAGER_ADMIN_SOCK", "").strip() or f"/tmp/ft_manager_admin_{int(manager_port)}.sock"


def _do_inject_one(rank: int, manager_port: int) -> None:
    """Send INJECT_FAILURE to manager admin socket (no files)."""
    path = _admin_sock_path(manager_port)
    payload = {"type": "INJECT_FAILURE", "rank": int(rank), "timestamp": time.time()}
    data = (json.dumps(payload) + "\n").encode("utf-8")
    wall = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        s.connect(path)
        s.sendall(data)
        logging.info(f"[FAULT INJECTED] rank={rank} wall_clock={wall} via_admin_sock={path}")
    finally:
        try:
            s.close()
        except OSError:
            pass


def run_fault_injector(rank: int, delay: float, args):
    """Single fault injection for testing."""
    wall = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    logging.info(f"Fault injection scheduled: rank {rank} after {delay}s (wall_clock={wall})")
    time.sleep(delay)
    try:
        _do_inject_one(rank, int(args.manager_port))
        time.sleep(5.0)
    except Exception as e:
        logging.error(f"Failed to inject rank {rank} via admin socket: {e}")


def run_multi_fault_injector(schedule: list, args):
    """Multi-fault injection: schedule = [(rank, delay_sec), ...], delays from job start."""
    t0 = time.time()
    for i, (rank, delay) in enumerate(schedule):
        wall = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        logging.info(f"Fault #{i+1} scheduled: rank {rank} at t={delay}s (wall_clock={wall})")
    for rank, delay in schedule:
        elapsed = time.time() - t0
        wait = max(0.0, delay - elapsed)
        if wait > 0:
            time.sleep(wait)
        try:
            _do_inject_one(rank, int(args.manager_port))
            time.sleep(2.0)  # brief pause between injections
        except Exception as e:
            logging.error(f"Failed to inject rank {rank}: {e}")


def main():
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    if args.role in ("manager", "agent") and args.ranks is None:
        logging.error("--ranks is required for manager and agent modes")
        return 1
    if not (args.trainer_script or "").strip():
        logging.error("--trainer-script is required")
        return 1

    # Multi-node srun: one process per GPU, RANK/LOCAL_RANK from SLURM or env
    if args.role == "srun":
        rank = int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", -1)))
        local_rank = int(os.environ.get("SLURM_LOCALID", os.environ.get("LOCAL_RANK", -1)))
        if rank < 0 or local_rank < 0:
            logging.error("srun mode requires SLURM_PROCID+SLURM_LOCALID or RANK+LOCAL_RANK in env")
            return 1
        if rank >= args.world_size:
            logging.error(f"rank {rank} >= world_size {args.world_size}")
            return 1
        injector_process = None
        if rank == 0:
            if args.inject_schedule:
                injector_process = multiprocessing.Process(
                    target=run_multi_fault_injector,
                    args=(args.inject_schedule, args),
                )
                injector_process.start()
            elif args.inject_failure_rank is not None:
                injector_process = multiprocessing.Process(
                    target=run_fault_injector,
                    args=(args.inject_failure_rank, args.inject_failure_delay, args),
                )
                injector_process.start()
        manager_process = None
        if rank == 0:
            manager_process = multiprocessing.Process(target=run_manager, args=(args,))
            manager_process.start()
            time.sleep(2.0)
        try:
            exit_code = run_agent(rank, local_rank, args)
            if rank == 0 and manager_process is not None and manager_process.is_alive():
                manager_process.terminate()
                manager_process.join(timeout=5)
        finally:
            if injector_process is not None and injector_process.is_alive():
                injector_process.terminate()
        return exit_code

    injector_process = None
    if args.inject_schedule:
        injector_process = multiprocessing.Process(
            target=run_multi_fault_injector,
            args=(args.inject_schedule, args),
        )
        injector_process.start()
    elif args.inject_failure_rank is not None:
        injector_process = multiprocessing.Process(
            target=run_fault_injector,
            args=(args.inject_failure_rank, args.inject_failure_delay, args),
        )
        injector_process.start()

    exit_code = 0
    try:
        processes = []
        if args.role in ("manager", "all"):
            mp = multiprocessing.Process(target=run_manager, args=(args,))
            mp.start()
            processes.append(("manager", mp))
            time.sleep(2.0)

        if args.role == "manager":
            ranks = args.ranks
            logging.info(f"Starting agents on manager node for ranks: {ranks}")
        elif args.role == "agent":
            ranks = args.ranks
        else:
            ranks = list(range(args.world_size))

        processes.extend(_start_agent_processes(ranks, args, single_node=(args.role == "all")))

        for name, p in processes:
            p.join()
            logging.info(f"{name} exited with code {p.exitcode}")
            if p.exitcode != 0:
                exit_code = p.exitcode
    except KeyboardInterrupt:
        logging.info("Interrupted, shutting down...")
        exit_code = 130
    finally:
        if injector_process is not None and injector_process.is_alive():
            injector_process.terminate()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())

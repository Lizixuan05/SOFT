"""NCCL topology manager: sole owner of dynamic-topology PG lifecycle.

Builds child snapshots from plans (sync); schedules finalize+destroy of old
topologies in a dedicated comm thread. All destroy_process_group for training
PGs happen only in _finalize_and_destroy_impl(), never in Runtime/RuntimeManager.
"""

import gc
import enum
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Callable, Dict, Any, Tuple

import torch
import torch.distributed as dist

try:
    from torch.distributed.distributed_c10d import ProcessGroupNCCL
except Exception:  # pragma: no cover - allow import without NCCL backend
    ProcessGroupNCCL = None

from .snapshot import ParallelTopologySnapshot
from .builder import TopologyPlan, build_topology_snapshot_from_plan

logger = logging.getLogger(__name__)


class NcclAsyncError(RuntimeError):
    """Raised when NCCL async operations fail."""
    pass


class _CleanupState(enum.Enum):
    PENDING = 0
    RUNNING = 1
    DONE = 2


@dataclass
class TopologyCleanupJob:
    """Lightweight job: topo_id, process_groups to destroy, extras (optional)."""
    topo_id: int
    process_groups: Tuple[dist.ProcessGroup, ...] = field(default_factory=tuple)
    extras: Dict[str, Any] = field(default_factory=dict)


class NcclTopologyManager:
    """NCCL topology manager: build_child_snapshot (sync), schedule_finalize_and_destroy (comm thread)."""

    def __init__(self, *, parent_pg: dist.ProcessGroup):
        if parent_pg is None:
            raise ValueError("parent_pg must be provided to NcclTopologyManager")

        backend = dist.get_backend(parent_pg)
        if backend is None or backend.lower() != "nccl":
            raise ValueError(
                f"NcclTopologyManager requires parent_pg with NCCL backend, got backend={backend!r}."
            )

        self._parent_pg = parent_pg
        self._rank = dist.get_rank(parent_pg)
        self._queue: queue.Queue = queue.Queue()
        self._error_queue: queue.Queue = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._started = False
        self._cleanup_states: Dict[int, _CleanupState] = {}
        self._lock = threading.Lock()

    def start(self) -> None:
        if self._started:
            logger.warning("NcclTopologyManager already started")
            return
        
        self._thread = threading.Thread(target=self._run_loop, daemon=True, name="nccl-topo-mgr")
        self._thread.start()
        self._started = True

    def stop(self, timeout: float = 10.0) -> None:
        if not self._started:
            return
        
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            if self._thread.is_alive():
                logger.warning("Communication thread did not stop in time")
        
        self._started = False
        logger.info("NcclTopologyManager communication thread stopped")
    
    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                job()
            except Exception as e:
                logger.error(f"Error executing job in communication thread: {e}", exc_info=True)
                self._error_queue.put(e)
            finally:
                self._queue.task_done()
        logger.info("Communication thread loop exited")

    def _enqueue(self, job: Callable[[], None]) -> None:
        if not self._started:
            raise RuntimeError("NcclTopologyManager not started. Call start() first.")
        self._queue.put(job)

    def wait_for_pending_operations(self, timeout: float = 2.0) -> bool:
        start_time = time.time()
        while not self._queue.empty() or self._queue.unfinished_tasks > 0:
            if time.time() - start_time > timeout:
                logger.warning(
                    f"Timeout waiting for operations after {timeout}s "
                    f"(queue size: {self._queue.qsize()}, unfinished: {self._queue.unfinished_tasks})"
                )
                return False
            time.sleep(0.01)
        
        return True

    def build_child_snapshot(
        self,
        plan: TopologyPlan,
        *,
        parent_pg: Optional[dist.ProcessGroup] = None,
        training_ranks: Optional[Tuple[int, ...]] = None,
        build_pg: bool = True,
        use_split_group: Optional[bool] = None,
    ) -> ParallelTopologySnapshot:
        """Build child snapshot from plan (sync in current thread; caller must barrier)."""
        if dist.get_rank() == 0:
            logger.info(f"Building child snapshot from plan: topo_id={plan.topo_id}")
        if build_pg and parent_pg is None:
            raise ValueError("build_child_snapshot(build_pg=True) requires explicit parent_pg.")
        if not build_pg:
            assert parent_pg is None

        snapshot = build_topology_snapshot_from_plan(
            plan,
            parent_pg=parent_pg,
            training_ranks=training_ranks,
            build_pg=build_pg,
            use_split_group=use_split_group,
        )
        
        if dist.get_rank() == 0:
            logger.info(f"Built child snapshot: topo_id={snapshot.topo_id}")
        return snapshot

    def schedule_finalize_and_destroy(self, snapshot: ParallelTopologySnapshot) -> None:
        """Enqueue cleanup job for snapshot's PGs; dedup by topo_id."""
        topo_id = snapshot.topo_id
        with self._lock:
            state = self._cleanup_states.get(topo_id)
            if state in (_CleanupState.PENDING, _CleanupState.RUNNING, _CleanupState.DONE):
                logger.debug(
                    f"[TopoMgr] Cleanup for topo_id={topo_id} already {state.name}, "
                    "skip re-schedule."
                )
                return
            self._cleanup_states[topo_id] = _CleanupState.PENDING
        job = self._build_cleanup_job_from_snapshot(snapshot)
        
        def _job():
            try:
                with self._lock:
                    self._cleanup_states[topo_id] = _CleanupState.RUNNING
                self._finalize_and_destroy_impl(job)
            finally:
                with self._lock:
                    self._cleanup_states[topo_id] = _CleanupState.DONE
        
        self._enqueue(_job)

    def _build_cleanup_job_from_snapshot(self, snapshot: ParallelTopologySnapshot) -> TopologyCleanupJob:
        topo_id = snapshot.topo_id
        pgs = list(snapshot.all_process_groups) if getattr(snapshot, "all_process_groups", None) else []
        uniq_pgs = tuple({id(pg): pg for pg in pgs if pg is not None}.values())
        logger.debug(
            f"Built cleanup job for topo_id={topo_id} with {len(uniq_pgs)} unique process groups"
        )
        return TopologyCleanupJob(
            topo_id=topo_id,
            process_groups=uniq_pgs,
            extras={},
        )

    def _release_job_and_gc(self, job: TopologyCleanupJob) -> None:
        job.process_groups = tuple()
        job.extras.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _finalize_and_destroy_impl(self, job: TopologyCleanupJob) -> None:
        topo_id = job.topo_id
        if ProcessGroupNCCL is None:
            self._destroy_all_groups_from_job(job)
            return

        nccl_groups = []
        other_groups = []

        for pg in job.process_groups:
            if pg is None:
                continue
            if isinstance(pg, ProcessGroupNCCL):
                nccl_groups.append(pg)
            else:
                other_groups.append(pg)

        # Ask NCCL PGs to shut down first to surface async errors.
        for pg in nccl_groups:
            try:
                pg.shutdown()
            except RuntimeError as e:
                # Idempotent: if already shutdown, treat as no-op
                logger.debug(f"ProcessGroupNCCL.shutdown for topo_id={topo_id}: {e} (treating as no-op)")
            except Exception as e:
                logger.warning(f"ProcessGroupNCCL.shutdown failed for topo_id={topo_id}: {e}")

        # Poll for completion/error with timeout; abort on any error.
        deadline = time.time() + 60.0
        pending = list(nccl_groups)
        while pending:
            status_pairs = []
            for pg in pending:
                try:
                    err = pg.get_error()
                except Exception as e:  # pragma: no cover - defensive
                    logger.warning(f"ProcessGroupNCCL.get_error failed for topo_id={topo_id}: {e}")
                    err = None

                if err is not None and str(err) not in ("Success", "ncclSuccess"):
                    logger.error(f"Detected NCCL async error during finalize for topo_id={topo_id}: {err}")
                    for abort_pg in pending:
                        try:
                            abort_pg.abort()
                        except Exception as abort_exc:
                            logger.warning(f"Abort failed for PG {abort_pg} (topo_id={topo_id}): {abort_exc}")
                    raise NcclAsyncError(f"NCCL async error during finalize: {err}")

                status_pairs.append((pg, err))

            pending = [pg for pg, err in status_pairs if err is None]

            if pending:
                if time.time() > deadline:
                    for abort_pg in pending:
                        try:
                            abort_pg.abort()
                        except Exception as abort_exc:
                            logger.warning(f"Abort failed for PG {abort_pg} (topo_id={topo_id}): {abort_exc}")
                    raise NcclAsyncError("Timeout waiting for NCCL finalize")
                time.sleep(0.01)

        # Destroy all process groups after NCCL is quiesced.
        for pg in nccl_groups + other_groups:
            try:
                dist.destroy_process_group(pg)
                logger.debug(f"Destroyed process group: {pg} (topo_id={topo_id})")
            except RuntimeError as e:
                # Idempotent: if already destroyed, treat as no-op
                logger.debug(
                    f"destroy_process_group for topo_id={topo_id} raised: {e} "
                    "(maybe already destroyed; treating as no-op)"
                )
            except Exception as e:
                logger.warning(f"Failed to destroy process group {pg} (topo_id={topo_id}): {e}")
        self._release_job_and_gc(job)
        if self._rank == 0:
            logger.info(f"Finished cleanup for topo_id={topo_id}")

    def _destroy_all_groups_from_job(self, job: TopologyCleanupJob) -> None:
        topo_id = job.topo_id
        for pg in job.process_groups:
            if pg is None:
                continue
            try:
                dist.destroy_process_group(pg)
                logger.debug(f"Destroyed process group: {pg} (topo_id={topo_id})")
            except RuntimeError as e:
                # Idempotent: if already destroyed, treat as no-op
                logger.debug(
                    f"destroy_process_group for topo_id={topo_id} raised: {e} "
                    "(maybe already destroyed; treating as no-op)"
                )
            except Exception as e:
                logger.warning(f"Failed to destroy process group {pg} (topo_id={topo_id}): {e}")
        self._release_job_and_gc(job)
        if self._rank == 0:
            logger.info(f"Finished cleanup for topo_id={topo_id}")


# Singleton
_manager_instance: Optional[NcclTopologyManager] = None
_manager_lock = threading.Lock()


def get_topology_manager(parent_pg: dist.ProcessGroup) -> NcclTopologyManager:
    """Get or create and start the singleton NcclTopologyManager."""
    global _manager_instance

    if _manager_instance is None:
        with _manager_lock:
            if _manager_instance is None:
                _manager_instance = NcclTopologyManager(parent_pg=parent_pg)
                _manager_instance.start()

    return _manager_instance


def reset_topology_manager() -> None:
    """Stop and clear the singleton (e.g. for testing or reconfig)."""
    global _manager_instance
    
    with _manager_lock:
        if _manager_instance is not None:
            _manager_instance.stop()
            _manager_instance = None

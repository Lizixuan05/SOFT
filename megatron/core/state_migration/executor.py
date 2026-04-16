"""Executor for shard copy tasks. Staging: _src_index (read-only), _staging_store (write)."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist

from megatron.core.state_migration.layer_mapping import unwrap_model_for_migration
from .state_registry import build_state_registry

from .types import (
    MigrationConfig, MigrationPlan, MigrationResult, MigrationStatus,
    MigrationPhase, ParamKey, ParamMeta, ShardCopyTask, StateKind, TensorView,
)

logger = logging.getLogger(__name__)
_LAYER_FQN_PATTERN = re.compile(
    r"^((?:decoder\.layers|language_model\.encoder\.layers|transformer\.layers|layers)\.)(\d+)(\..*)$"
)


class StateMigrationExecutor:
    """Executes shard copy tasks. _src_index (read-only), _staging_store (write), zero-copy result."""

    def __init__(
        self,
        model,
        plan: MigrationPlan,
        config: MigrationConfig,
        dist_opt=None,
        verify_src_unchanged: bool = False,
        phase1_training_pg=None,
        phase2_training_pg=None,
    ):
        self._raw_model = model
        self._base_model = unwrap_model_for_migration(model)
        self._plan = plan
        self._config = config
        self._dist_opt = dist_opt
        self._phase1_training_pg = phase1_training_pg
        self._phase2_training_pg = phase2_training_pg
        self._active_training_pg = None
        self._copy_stream = torch.cuda.Stream(priority=-1)
        self._status = MigrationStatus.IDLE
        self._verify_src_unchanged = verify_src_unchanged
        self._rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else -1
        
        self._state_registry = build_state_registry(self._base_model, self._dist_opt)

        # READ-ONLY: Source index pointing to old model/optimizer (never written to)
        self._src_index: Dict[str, torch.Tensor] = self._build_src_index()
        
        # For verification: cache source data pointers to detect accidental writes
        self._src_data_ptrs: Set[int] = set()
        if self._verify_src_unchanged:
            self._src_data_ptrs = {t.data_ptr() for t in self._src_index.values()}
        
        # WRITE-ONLY: Staging store for all destination writes
        self._staging_store: Dict[str, torch.Tensor] = {}
        self._alloc_staging()
        
        # Migration result - populated after run_blocking()
        self._migration_result: MigrationResult = MigrationResult()
        self._current_phase: MigrationPhase = MigrationPhase.PHASE1_IMPORT
        self._last_executed_recv_keys: Optional[Set[str]] = None

    _OPT_SUFFIXES = (".__fp32_master_weight", ".step", ".exp_avg", ".exp_avg_sq")

    @staticmethod
    def _base_param_fqn(param_fqn: str) -> str:
        """Strip optimizer suffix for task filter key."""
        for suf in StateMigrationExecutor._OPT_SUFFIXES:
            if param_fqn.endswith(suf):
                return param_fqn[: -len(suf)]
        return param_fqn

    @property
    def status(self) -> MigrationStatus:
        return self._status

    def _alloc_staging(self) -> None:
        """Pre-allocate staging from plan.dst_meta. Uses zeros() for safe coverage gaps."""
        dst_meta = self._plan.dst_meta or {}
        sliced_keys = sum(1 for m in dst_meta.values() if m.slice_intervals is not None)
        for key, meta in dst_meta.items():
            self._staging_store[key] = torch.zeros(
                meta.shape, dtype=meta.dtype, device=meta.device or "cuda"
            )
        
        if self._staging_store:
            total_bytes = sum(t.numel() * t.element_size() for t in self._staging_store.values())
            logger.debug(
                f"[Rank {self._rank}] Allocated {len(self._staging_store)} staging buffers "
                f"({sliced_keys} with slices), total {total_bytes / 1024 / 1024:.2f} MB"
            )

    def run_phase(
        self,
        phase: MigrationPhase,
        merge_into_result: bool = False,
    ) -> MigrationResult:
        """Execute one phase. merge_into_result merges into existing staging/result."""
        self._status = MigrationStatus.RUNNING
        if not merge_into_result:
            self._migration_result = MigrationResult()
        self._current_phase = phase
        self._active_training_pg = (
            self._phase1_training_pg
            if phase == MigrationPhase.PHASE1_IMPORT
            else self._phase2_training_pg
        )
        try:
            self._ensure_pgs_exist()
            with torch.no_grad():
                self._execute_plan(phase)
            self._collect_migration_result()
            self._status = MigrationStatus.COMPLETED
            return self._migration_result
        except Exception as e:
            logger.error(f"Migration failed on rank {self._rank}: {e}")
            self._status = MigrationStatus.FAILED
            raise
    
    def _collect_migration_result(self) -> None:
        """Collect staging refs into MigrationResult (zero-copy). Count tasks, optionally verify src."""
        recv_count = local_copy_count = 0
        seen_keys: Set[str] = set()
        recv_tasks = self._plan.local_recv_tasks
        if self._last_executed_recv_keys is not None:
            recv_tasks = [t for t in recv_tasks if t.dst.param_fqn in self._last_executed_recv_keys]
        for task in recv_tasks:
            param_fqn = task.dst.param_fqn
            if task.src_rank == task.dst_rank:
                local_copy_count += 1
            else:
                recv_count += 1
            if param_fqn in seen_keys:
                continue
            seen_keys.add(param_fqn)
            
            if param_fqn not in self._staging_store:
                logger.error(f"[Rank {self._rank}] Staging tensor missing for {param_fqn}")
                continue
                
            self._migration_result.tensors[param_fqn] = self._staging_store[param_fqn].detach()

        self._migration_result.num_recv_tasks = recv_count
        self._migration_result.num_send_tasks = sum(
            1 for t in self._plan.local_send_tasks if t.src_rank != t.dst_rank
        )
        self._migration_result.num_local_copy_tasks = local_copy_count
        self._migration_result.is_staging_ref = True
        
        # Safety assertion: verify source tensors were not modified
        if self._verify_src_unchanged:
            self._verify_src_integrity()
    
    def _verify_src_integrity(self) -> None:
        """Debug assert: source tensors unchanged during migration."""
        for key, tensor in self._src_index.items():
            if tensor.data_ptr() not in self._src_data_ptrs:
                logger.warning(
                    f"[Rank {self._rank}] Source tensor {key} data_ptr changed during migration"
                )
    
    def get_migration_result(self) -> MigrationResult:
        """Return the migration result after execution."""
        return self._migration_result

    def _ensure_pgs_exist(self) -> None:
        """Ensure migration communication is ready (no-op: we use root_training_group)."""
        logger.debug(f"[Rank {self._rank}] Using root_training_group for migration (no new PGs created)")

    def _resolve_src(self, view: TensorView) -> torch.Tensor:
        """Resolve view to tensor from _src_index (read-only)."""
        name = view.param_fqn
        
        if name not in self._src_index:
            if self._current_phase == MigrationPhase.PHASE2_RESHARD and name in self._staging_store:
                param = self._staging_store[name]
                flat = param.view(-1)
                return flat[view.offset : view.offset + view.numel].view(view.shape)
            debug_msg = self._build_param_mismatch_debug(name)
            raise KeyError(
                f"[Rank {self._rank}] Source parameter '{name}' not found. "
                "Planner and executor parameter namespaces differ.\n"
                f"{debug_msg}"
            )
        
        param = self._src_index[name]
        flat = param.view(-1)
        return flat[view.offset : view.offset + view.numel].view(view.shape)
    
    def _resolve_dst(self, view: TensorView) -> torch.Tensor:
        """Resolve view to staging buffer (write-only). Alloc on-demand if missing."""
        name = view.param_fqn
        
        if name not in self._staging_store:
            logger.warning(
                f"[Rank {self._rank}] Staging for {name} not pre-allocated, "
                "allocating on-demand (plan.dst_meta may be incomplete)"
            )
            self._staging_store[name] = torch.zeros(
                view.shape, dtype=view.dtype, device="cuda"
            )
        
        staging = self._staging_store[name]
        if self._verify_src_unchanged and staging.data_ptr() in self._src_data_ptrs:
            raise RuntimeError(
                f"[Rank {self._rank}] CRITICAL: Destination {name} points to source storage! "
                "This would corrupt the old model."
            )
        
        flat = staging.view(-1)
        return flat[view.offset : view.offset + view.numel].view(view.shape)

    def _build_src_index(self) -> Dict[str, torch.Tensor]:
        """Build READ-ONLY source index based on required send tasks."""
        required: Set[ParamKey] = set()
        for task in self._plan.local_send_tasks:
            required.add(ParamKey(task.src.param_fqn, task.state_kind))

        src_index: Dict[str, torch.Tensor] = {}
        missing: list[ParamKey] = []
        fallback_hits = 0

        # Build a lightweight fallback index for layer-key mismatches:
        # (kind, prefix, suffix) -> {layer_idx: tensor}
        layer_bucket: Dict[Tuple[StateKind, str, str], Dict[int, torch.Tensor]] = {}
        for k, t in self._state_registry.tensors.items():
            m = _LAYER_FQN_PATTERN.match(k.fqn)
            if m is None:
                continue
            bucket_key = (k.kind, m.group(1), m.group(3))
            layer_bucket.setdefault(bucket_key, {})[int(m.group(2))] = t

        # Infer a dominant global->local layer shift if planner/executor spaces differ.
        shift_hist: Dict[int, int] = {}
        for req in required:
            m = _LAYER_FQN_PATTERN.match(req.fqn)
            if m is None:
                continue
            bucket_key = (req.kind, m.group(1), m.group(3))
            idx_map = layer_bucket.get(bucket_key)
            if not idx_map:
                continue
            req_idx = int(m.group(2))
            for local_idx in idx_map.keys():
                d = req_idx - local_idx
                shift_hist[d] = shift_hist.get(d, 0) + 1
        inferred_shift = max(shift_hist.items(), key=lambda kv: kv[1])[0] if shift_hist else 0

        for param_key in required:
            tensor = self._state_registry.get(param_key)
            if tensor is None:
                m = _LAYER_FQN_PATTERN.match(param_key.fqn)
                if m is not None:
                    bucket_key = (param_key.kind, m.group(1), m.group(3))
                    idx_map = layer_bucket.get(bucket_key)
                    if idx_map:
                        req_idx = int(m.group(2))
                        preferred_local_idx = req_idx - inferred_shift
                        tensor = idx_map.get(preferred_local_idx)
                        if tensor is None and len(idx_map) == 1:
                            tensor = next(iter(idx_map.values()))
                        if tensor is not None:
                            fallback_hits += 1
            if tensor is None:
                missing.append(param_key)
                continue
            src_index[param_key.fqn] = tensor

        if missing:
            details = "\n".join([f"  - {m.fqn} ({m.kind.name})" for m in missing])
            raise RuntimeError(
                f"[Rank {self._rank}] Missing source tensors for required send tasks:\n{details}"
            )
        return src_index

    def _safe_named_parameters(self, module) -> dict[str, torch.nn.Parameter]:
        if hasattr(module, "named_parameters"):
            try:
                return dict(module.named_parameters())
            except Exception:
                return {}
        if isinstance(module, (list, tuple)) and module:
            inner = module[0]
            if hasattr(inner, "named_parameters"):
                try:
                    return dict(inner.named_parameters())
                except Exception:
                    return {}
        return {}

    def _build_param_mismatch_debug(self, name: str) -> str:
        lines = []
        lines.append(f"  [DEBUG] base_model type: {type(self._base_model).__name__}")
        lines.append(f"  [DEBUG] raw_model  type: {type(self._raw_model).__name__}")

        src_named = self._src_index
        raw_named = self._safe_named_parameters(self._raw_model)

        variants = [name]
        if name.startswith("module."):
            variants.append(name[len("module.") :])
        else:
            variants.append("module." + name)

        lines.append("  [DEBUG] Try variants in src_index:")
        for variant in variants:
            lines.append(f"    - {variant}: {'FOUND' if variant in src_named else 'missing'}")

        lines.append("  [DEBUG] Try variants on raw_model:")
        for variant in variants:
            lines.append(f"    - {variant}: {'FOUND' if variant in raw_named else 'missing'}")

        similar = [k for k in src_named if k.endswith(name.split(".")[-1])]
        if similar:
            lines.append("  [DEBUG] Similar names in src_index:")
            for i, key in enumerate(sorted(similar)[:10]):
                lines.append(f"    [{i}] {key}")

        return "\n".join(lines)

    def _choose_pg_for_task(self, task: ShardCopyTask):
        """PG for migration. Prefer phase-specific PG; else root_training_group."""
        if self._active_training_pg is not None:
            return self._active_training_pg
        from megatron.core.dynamic_topology import TopologyRegistry
        registry = TopologyRegistry.get_instance()
        pg_key = getattr(task, "pg_key", None)
        if pg_key == "fallback":
            pg_key = "root_training_group"
        for snapshot in (registry.next(), registry.active()):
            if snapshot is not None:
                root_pg = getattr(snapshot, "root_training_group", None)
                if root_pg is not None and pg_key == "root_training_group":
                    return root_pg
        logger.warning("No root_training_group found, using default PG for migration")
        return None

    # ------------------------------------------------------------------
    # All P2P: single batch isend/irecv for all tasks (no chunking)
    # ------------------------------------------------------------------

    def _execute_plan(self, phase: MigrationPhase):
        """Execute plan with one P2P batch: all sends/recvs via batch_isend_irecv."""
        rank = self._rank
        tasks_sorted = self._plan.get_sorted_tasks()
        tasks_sorted = [t for t in tasks_sorted if t.phase == phase]
        if not tasks_sorted:
            self._last_executed_recv_keys = set()
            return
        self._last_executed_recv_keys = {
            t.dst.param_fqn for t in tasks_sorted if t.dst_rank == rank
        }

        ops: List[dist.P2POp] = []
        post_copies: List[Tuple[torch.Tensor, torch.Tensor]] = []
        local_copy_event: Optional[torch.cuda.Event] = None

        for task in tasks_sorted:
            src_rank = task.src_rank
            dst_rank = task.dst_rank

            if rank not in (src_rank, dst_rank):
                continue

            if src_rank == dst_rank == rank:
                src_t = self._resolve_src(task.src)
                dst_t = self._resolve_dst(task.dst)
                with torch.cuda.stream(self._copy_stream):
                    dst_t.copy_(src_t)
                    if local_copy_event is None:
                        local_copy_event = torch.cuda.Event()
                    self._copy_stream.record_event(local_copy_event)
                continue

            pg = self._choose_pg_for_task(task)
            if pg is None:
                raise RuntimeError(
                    f"[Rank {rank}] No PG for {src_rank}->{dst_rank} "
                    f"({task.src.param_fqn})"
                )

            if rank == src_rank:
                src_t = self._resolve_src(task.src)
                if src_t.numel() != task.src.numel:
                    raise RuntimeError(
                        f"[Rank {rank}] src numel mismatch for "
                        f"{task.src.param_fqn}: {src_t.numel()} vs {task.src.numel}"
                    )
                buf = src_t if src_t.is_contiguous() else src_t.contiguous()
                ops.append(dist.P2POp(dist.isend, buf, dst_rank, group=pg))
            elif rank == dst_rank:
                dst_t = self._resolve_dst(task.dst)
                if dst_t.numel() != task.dst.numel:
                    raise RuntimeError(
                        f"[Rank {rank}] dst numel mismatch for "
                        f"{task.dst.param_fqn}: {dst_t.numel()} vs {task.dst.numel}"
                    )
                if dst_t.is_contiguous():
                    recv_t = dst_t.view(task.dst.shape)
                else:
                    recv_t = torch.empty(
                        task.dst.numel, device=dst_t.device, dtype=dst_t.dtype,
                    ).view(task.dst.shape)
                    post_copies.append((dst_t, recv_t))
                ops.append(dist.P2POp(dist.irecv, recv_t, src_rank, group=pg))

        reqs = dist.batch_isend_irecv(ops) if ops else []
        if local_copy_event is not None:
            torch.cuda.current_stream().wait_event(local_copy_event)
        for req in reqs:
            req.wait()
        if post_copies:
            with torch.cuda.stream(self._copy_stream):
                for dst_t, recv_t in post_copies:
                    dst_t.copy_(recv_t.view_as(dst_t))
            self._copy_stream.synchronize()

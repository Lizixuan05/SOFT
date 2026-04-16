import hashlib
import logging
import pickle
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch

# Stage identifiers are plain stage IDs for homogeneous PP, or (replica_id, stage_id)
# for heterogeneous snapshots where replicas have different PP depths.
StageKey = int | Tuple[int, int]

BUFFER_SUFFIX_WHITELIST: Tuple[str, ...] = (
    "running_mean",
    "running_var",
    "num_batches_tracked",
)


@dataclass(frozen=True)
class ParamKey:
    """Stable identifier for parameter+state kind combos."""

    fqn: str
    kind: "StateKind"


def iter_model_tensors(
    model: "torch.nn.Module",
    buffer_whitelist: Optional[Tuple[str, ...]] = BUFFER_SUFFIX_WHITELIST,
    name_transform: Optional[Callable[[str], str]] = None,
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Yield (name, tensor) for params and persistent buffers (state_dict-equivalent naming)."""

    for name, param in model.named_parameters():
        yield name_transform(name) if name_transform else name, param

    # Match state_dict semantics: only persistent buffers participate.
    for module_prefix, module in model.named_modules(remove_duplicate=False):
        non_persistent = getattr(module, "_non_persistent_buffers_set", set())
        for buffer_name, buffer in module._buffers.items():
            if buffer is None or buffer_name in non_persistent:
                continue

            if "_extra_state" in buffer_name:
                continue

            full_name = f"{module_prefix}.{buffer_name}" if module_prefix else buffer_name

            if buffer_whitelist is not None and not any(
                full_name.endswith(suffix) for suffix in buffer_whitelist
            ):
                continue

            yield name_transform(full_name) if name_transform else full_name, buffer


def make_global_fqn(prefix: str, layer_id: int, suffix: str) -> str:
    """Construct global param FQN: prefix.layer_id.suffix."""
    return f"{prefix}.{layer_id}.{suffix}"


@dataclass
class ParamMeta:
    """Metadata for a destination parameter/state tensor.
    
    Used by executor to pre-allocate staging buffers with correct
    shape, dtype, and numel before migration starts.
    
    IMPORTANT: The shape/numel here represent the STAGING buffer size, which may
    be flat (1D) if multiple slices are merged. The original_shape field stores
    the true parameter shape for reshape during load.
    """
    key: str                    # param_fqn or optimizer_state_key
    shape: Tuple[int, ...]      # staging buffer shape (may be flat)
    dtype: torch.dtype
    numel: int                  # staging buffer numel
    device: str = "cuda"
    kind: "StateKind" = None    # PARAM / OPT_STATE / BUFFER / RNG
    
    # True parameter shape (from source model), for reshape during load
    original_shape: Tuple[int, ...] = None
    
    # Whether shape was inferred from tasks (True) or known explicitly (False)
    # If inferred, rebuild should verify against target model's actual shape
    is_shape_inferred: bool = True
    
    # Coverage info for validation (intervals that will be written)
    # List of (offset, numel) tuples; empty means single full tensor
    slice_intervals: List[Tuple[int, int]] = None


def parse_global_fqn(fqn: str) -> Optional[Tuple[str, int, str]]:
    """Parse param FQN into (prefix, layer_id, suffix); None if not parseable."""
    parts = fqn.split(".")
    for i, part in enumerate(parts):
        if part.isdigit():
            prefix = ".".join(parts[:i])
            layer_id = int(part)
            suffix = ".".join(parts[i + 1:])
            return (prefix, layer_id, suffix)
    return None


@dataclass
class MigrationResult:
    """Result of state migration execution.
    
    Contains all migrated tensors keyed by their global parameter FQN.
    This is the output of Phase B (migration execution) and input to
    Phase C (model rebuild).
    
    STAGING SUPPORT: By default, tensors directly reference the staging buffers
    (no clone). Caller can use assign=True loading or explicitly clone if needed.
    
    IMPORTANT:     Staging tensors may be flat (1D). Use build_model_state_dict() for loading.
    """
    
    tensors: Dict[str, torch.Tensor] = field(default_factory=dict)
    
    # Type A/B: True = repair can self-heal; False = need donors. Set when repair_ranks passed to prepare().
    repair_has_full_state: Optional[bool] = None
    # Type B only: (unit_id, src_rank, dst_rank) for units that must be imported from donors.
    repair_need_migration: Optional[List[Tuple[str, int, int]]] = None

    # Metadata for debugging/validation
    num_recv_tasks: int = 0
    num_send_tasks: int = 0
    num_local_copy_tasks: int = 0
    
    # Whether tensors are staging references (no clone) or cloned copies
    is_staging_ref: bool = True
    
    def get(self, fqn: str, clone: bool = False) -> Optional[torch.Tensor]:
        """Get a migrated tensor by its FQN.
        
        Args:
            fqn: Parameter fully qualified name
            clone: If True, return a cloned copy; otherwise return staging ref
        """
        tensor = self.tensors.get(fqn)
        if tensor is not None and clone:
            return tensor.detach().clone()
        return tensor
    
    def has(self, fqn: str) -> bool:
        """Check if a tensor was migrated."""
        return fqn in self.tensors
    
    def keys(self):
        """Return all migrated parameter FQNs."""
        return self.tensors.keys()
    
    def __len__(self):
        return len(self.tensors)
    
    # =========================================================================
    # Optimizer state key suffixes - used to distinguish model vs optimizer state
    # =========================================================================
    _OPT_STATE_SUFFIXES = (
        ".__fp32_master_weight",
        ".exp_avg",
        ".exp_avg_sq", 
        ".step",
    )
    
    def _is_optimizer_state_key(self, key: str) -> bool:
        """Check if a key belongs to optimizer state (not model parameters)."""
        return any(key.endswith(suffix) for suffix in self._OPT_STATE_SUFFIXES)
    
    def build_model_state_dict(
        self,
        new_model: "torch.nn.Module",
        strict: bool = True,
        key_transform: Optional[Callable[[str], str]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Build state_dict for load_state_dict(..., assign=True). Filters to model params, validates dtype/numel, reshapes by view."""
        load_sd = {}

        for raw_key, target_tensor in iter_model_tensors(new_model):
            key = key_transform(raw_key) if key_transform else raw_key

            # Skip if this key was not migrated
            if key not in self.tensors:
                if strict:
                    raise KeyError(f"Missing key in staging: {key}")
                continue

            src = self.tensors[key]

            # dtype must match for zero-copy (no casting allowed)
            if src.dtype != target_tensor.dtype:
                raise TypeError(
                    f"dtype mismatch for {key}: staging={src.dtype}, target={target_tensor.dtype}. "
                    "Zero-copy requires identical dtypes."
                )

            if src.numel() != target_tensor.numel():
                raise ValueError(
                    f"numel mismatch for {key}: staging={src.numel()}, target={target_tensor.numel()}"
                )

            # Zero-copy view to target shape (no data movement)
            if src.shape != target_tensor.shape:
                src = src.view(target_tensor.shape)

            load_sd[raw_key] = src

        return load_sd

    def get_optimizer_keys(self) -> List[str]:
        """Return keys that belong to optimizer state."""
        return [k for k in self.tensors.keys() if self._is_optimizer_state_key(k)]
    
    @staticmethod
    def verify_zero_copy(
        staging: Dict[str, torch.Tensor],
        model: "torch.nn.Module",
    ) -> Tuple[bool, List[str]]:
        """Verify that model parameters point to staging storage (zero-copy success).
        
        Call this AFTER load_state_dict(assign=True) to verify zero-copy worked.
        
        Args:
            staging: The original staging tensors (before load)
            model: The model after load_state_dict(assign=True)
            
        Returns:
            (success, mismatched_keys): success is True if all params share storage
        """
        mismatched = []
        model_sd = model.state_dict()
        
        for key, model_tensor in model_sd.items():
            if key not in staging:
                continue
            
            staging_tensor = staging[key]
            # Check if they share the same underlying storage
            if model_tensor.data_ptr() != staging_tensor.data_ptr():
                mismatched.append(key)
        
        return len(mismatched) == 0, mismatched


class StateKind(Enum):
    """Kinds of state that can be migrated."""

    PARAM = auto()
    FP32_MASTER = auto()
    STEP = auto()
    MOMENTUM_1 = auto()
    MOMENTUM_2 = auto()


class MigrationPhase(Enum):
    """Migration execution phase."""

    PHASE1_IMPORT = auto()
    PHASE2_RESHARD = auto()


@dataclass
class TensorView:
    """Description of a tensor slice owned by the local rank."""

    param_fqn: str
    offset: int
    numel: int
    shape: Tuple[int, ...]
    dtype: torch.dtype


@dataclass
class ShardCopyTask:
    """One src->dst copy task for a linear tensor slice."""

    state_kind: StateKind
    src_rank: int
    dst_rank: int
    src: TensorView
    dst: TensorView
    src_stage: StageKey | None = None
    dst_stage: StageKey | None = None
    pg_key: str | None = None
    phase: MigrationPhase = MigrationPhase.PHASE2_RESHARD


@dataclass
class MigrationPlan:
    """Planner output capturing all tasks and local subsets.
    
    KEY FIX: Now includes old_pp_stage_ranks and new_pp_stage_ranks to ensure
    the executor uses the exact same topology snapshots as the planner, avoiding
    stale global state dependencies.
    
    STAGING SUPPORT: dst_meta provides full shape/dtype/numel for each destination
    key, enabling executor to pre-allocate staging buffers upfront.
    """

    global_tasks: List[ShardCopyTask]
    local_send_tasks: List[ShardCopyTask]
    local_recv_tasks: List[ShardCopyTask]
    total_bytes: int
    
    # Stage→ranks mappings from topology snapshots
    # These are captured at planning time to ensure executor consistency
    old_pp_stage_ranks: Dict[StageKey, Tuple[int, ...]] = None
    new_pp_stage_ranks: Dict[StageKey, Tuple[int, ...]] = None
    
    # Destination parameter metadata for staging allocation
    # key -> ParamMeta with full shape/dtype/numel
    dst_meta: Dict[str, "ParamMeta"] = None

    _GLOBAL_ORDER_VERSION = 1

    def get_sorted_tasks(self) -> List[ShardCopyTask]:
        """Return tasks sorted in a stable, global order.

        The ordering is used by both the planner and executor to guarantee
        consistent P2P launch order across ranks.
        """

        def _sort_stage_key(stage: StageKey | None) -> Tuple[int, int, int]:
            if stage is None:
                return (-1, -1, -1)
            if isinstance(stage, tuple):
                replica_id, stage_id = stage
                return (1, int(replica_id), int(stage_id))
            return (0, int(stage), -1)

        def _sort_key(task: ShardCopyTask):
            return (
                task.phase.value,
                task.src_rank,
                task.dst_rank,
                _sort_stage_key(task.src_stage),
                _sort_stage_key(task.dst_stage),
                task.src.param_fqn,
                task.src.offset,
                task.state_kind.name,
                task.src.numel,
                task.dst.param_fqn,
                task.dst.offset,
                task.dst.numel,
            )

        if not hasattr(self, "_tasks_sorted"):
            self._tasks_sorted = sorted(self.global_tasks or [], key=_sort_key)
        return self._tasks_sorted

    def global_order_hash(self) -> int:
        """Hash of the globally sorted task order for sanity checks."""

        tasks = self.get_sorted_tasks()
        hasher = hashlib.blake2b(digest_size=8)

        for task in tasks:
            components = (
                self._GLOBAL_ORDER_VERSION,
                task.phase.name,
                task.state_kind.name,
                task.src_rank,
                task.dst_rank,
                task.src.param_fqn,
                task.src.offset,
                task.src.numel,
                task.dst.param_fqn,
                task.dst.offset,
                task.dst.numel,
            )
            line = "|".join(str(c) for c in components)
            hasher.update(line.encode("utf-8"))
            hasher.update(b"\n")

        return int.from_bytes(hasher.digest(), byteorder="big", signed=False)

    # =========================================================================
    # Wire serialization helpers (control-plane friendly, CPU/Gloo)
    # =========================================================================
    @staticmethod
    def _dtype_to_str(dtype: torch.dtype) -> str:
        return str(dtype)

    @staticmethod
    def _dtype_from_str(dtype_str: str) -> torch.dtype:
        mapping = {
            str(torch.float32): torch.float32,
            str(torch.float16): torch.float16,
            str(torch.bfloat16): torch.bfloat16,
            str(torch.int64): torch.int64,
            str(torch.int32): torch.int32,
            str(torch.int8): torch.int8,
            str(torch.bool): torch.bool,
            str(torch.uint8): torch.uint8,
        }
        if dtype_str not in mapping:
            raise ValueError(f"Unsupported dtype in migration wire format: {dtype_str}")
        return mapping[dtype_str]

    @staticmethod
    def _view_to_wire(view: TensorView, fqn_table: Dict[str, int]) -> Dict:
        if view.param_fqn not in fqn_table:
            fqn_table[view.param_fqn] = len(fqn_table)
        return {
            "fqn_idx": fqn_table[view.param_fqn],
            "offset": int(view.offset),
            "numel": int(view.numel),
            "shape": tuple(int(x) for x in view.shape),
            "dtype": MigrationPlan._dtype_to_str(view.dtype),
        }

    @staticmethod
    def _view_from_wire(view_wire: Dict, fqn_list: List[str]) -> TensorView:
        return TensorView(
            param_fqn=fqn_list[view_wire["fqn_idx"]],
            offset=int(view_wire["offset"]),
            numel=int(view_wire["numel"]),
            shape=tuple(int(x) for x in view_wire["shape"]),
            dtype=MigrationPlan._dtype_from_str(view_wire["dtype"]),
        )

    def to_wire(self) -> Dict:
        """Serialize plan into a pickle-friendly wire format (CPU/Gloo)."""

        fqn_table: Dict[str, int] = {}
        tasks_wire = []
        for task in self.global_tasks or []:
            src_view = self._view_to_wire(task.src, fqn_table)
            dst_view = self._view_to_wire(task.dst, fqn_table)
            tasks_wire.append(
                {
                    "phase": task.phase.name,
                    "kind": task.state_kind.name,
                    "src_rank": int(task.src_rank),
                    "dst_rank": int(task.dst_rank),
                    "src_stage": task.src_stage,
                    "dst_stage": task.dst_stage,
                    "pg_key": task.pg_key,
                    "src_view": src_view,
                    "dst_view": dst_view,
                }
            )

        fqn_list = [None] * len(fqn_table)
        for name, idx in fqn_table.items():
            fqn_list[idx] = name

        return {
            "wire_version": 1,
            "tasks": tasks_wire,
            "fqn_table": fqn_list,
            "old_pp_stage_ranks": self.old_pp_stage_ranks,
            "new_pp_stage_ranks": self.new_pp_stage_ranks,
        }

    @classmethod
    def from_wire(cls, wire: Dict, rank: int) -> "MigrationPlan":
        assert isinstance(wire, dict), "wire must be a dict"
        assert wire.get("wire_version") == 1, "Unsupported wire version"

        fqn_list = wire.get("fqn_table", [])
        tasks = []
        for task_wire in wire.get("tasks", []):
            state_kind = StateKind[task_wire["kind"]]
            phase_name = task_wire.get("phase", MigrationPhase.PHASE2_RESHARD.name)
            phase = MigrationPhase[phase_name]
            src_view = cls._view_from_wire(task_wire["src_view"], fqn_list)
            dst_view = cls._view_from_wire(task_wire["dst_view"], fqn_list)
            task = ShardCopyTask(
                state_kind=state_kind,
                src_rank=int(task_wire["src_rank"]),
                dst_rank=int(task_wire["dst_rank"]),
                src=src_view,
                dst=dst_view,
                src_stage=task_wire.get("src_stage"),
                dst_stage=task_wire.get("dst_stage"),
                pg_key=task_wire.get("pg_key"),
                phase=phase,
            )
            tasks.append(task)

        local_send = [t for t in tasks if t.src_rank == rank]
        local_recv = [t for t in tasks if t.dst_rank == rank]
        total_bytes = sum(t.src.numel * t.src.dtype.itemsize for t in tasks)

        plan = cls(
            global_tasks=tasks,
            local_send_tasks=local_send,
            local_recv_tasks=local_recv,
            total_bytes=total_bytes,
            old_pp_stage_ranks=wire.get("old_pp_stage_ranks"),
            new_pp_stage_ranks=wire.get("new_pp_stage_ranks"),
            dst_meta=None,
        )
        plan._tasks_sorted = plan.get_sorted_tasks()
        plan._global_order_hash = plan.global_order_hash()
        return plan

    def wire_size_bytes(self) -> int:
        """Return approximate serialized wire size for diagnostics."""

        return len(pickle.dumps(self.to_wire(), protocol=4))


@dataclass
class MigrationConfig:
    """Runtime knobs for executor.
    
    Bug 4 Fix: bucket_bytes increased from 64MB to 512MB to prevent deadlocks.
    Small buckets can cause send/recv mismatches when tasks are bucketed differently
    across ranks, leading to communication deadlocks.
    """

    bucket_bytes: int = 512 * 1024 * 1024  # 512MB - larger to prevent deadlocks
    use_p2p_pg: bool = True
    max_inflight_buckets: int = 2


class MigrationStatus(Enum):
    """State migration lifecycle status."""

    IDLE = auto()
    PLANNING = auto()
    RUNNING = auto()
    COMPLETED = auto()
    FAILED = auto()


def load_migrated_state_zero_copy(
    new_model: "torch.nn.Module",
    migration_result: MigrationResult,
    verify: bool = True,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, torch.Tensor]:
    """Load migrated state into new model with zero-copy (assign=True). Call before optimizer and DDP. Returns staging tensors dict."""
    _logger = logger or logging.getLogger(__name__)
    
    # Keep reference to staging tensors for verification
    staging_tensors = migration_result.tensors
    
    # Build state_dict with correct shapes (view only)
    state_dict = migration_result.build_model_state_dict(new_model, strict=True)
    
    _logger.debug(f"Loading {len(state_dict)} parameters with assign=True (zero-copy)")
    
    # Zero-copy load: parameters take over staging storage
    new_model.load_state_dict(state_dict, strict=True, assign=True)
    
    # Verify zero-copy success
    if verify:
        success, mismatched = MigrationResult.verify_zero_copy(staging_tensors, new_model)
        if not success:
            _logger.warning(
                f"Zero-copy verification failed for {len(mismatched)} keys: "
                f"{mismatched[:5]}{'...' if len(mismatched) > 5 else ''}"
            )
            # This could happen with shared parameters (weight tying)
            # Not necessarily an error, but worth logging
        else:
            _logger.debug("Zero-copy verification passed: all parameters share staging storage")
    
    return staging_tensors

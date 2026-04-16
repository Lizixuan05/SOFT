"""Helpers for deriving a stable layer→parameter mapping.

This module focuses on building a deterministic mapping from layer indices to
parameter names for state migration. It enforces several invariants to avoid
ambiguous mappings and fails fast on unsupported layouts (e.g., FSDP
flattening).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import torch
from torch import nn
from torch.nn.parallel import DistributedDataParallel

logger = logging.getLogger(__name__)


def _get_layer_offset_from_model(model: nn.Module) -> int:
    """Extract layer offset from model's TransformerConfig if available.
    
    Bug 1 Fix: In pipeline parallel, local layer indices (0, 1, 2, ...) must be
    converted to global layer indices for correct cross-stage migration planning.
    
    Returns:
        Layer offset for this PP stage, or 0 if not in PP mode or config unavailable.
    """
    # Prefer per-layer metadata from the model itself. This is robust when
    # parallel_state has already switched to a different topology.
    try:
        model_unwrapped = unwrap_model_for_migration(model)
        container, _, _ = _find_layer_container(model_unwrapped)
        first_layer = container[0] if len(container) > 0 else None
        layer_number = getattr(first_layer, "layer_number", None)
        if isinstance(layer_number, int) and layer_number > 0:
            offset = layer_number - 1
            return offset
    except Exception:
        pass

    try:
        from megatron.core import parallel_state
        from megatron.core.transformer.transformer_layer import get_transformer_layer_offset
    except ImportError:
        return 0
    
    # Try to get config from model (handles various wrapper levels)
    config = None
    model_to_check = model
    
    # Unwrap common wrappers to find the base model with config
    for _ in range(10):  # Prevent infinite loop
        if hasattr(model_to_check, 'config'):
            config = model_to_check.config
            break
        elif hasattr(model_to_check, 'module'):
            model_to_check = model_to_check.module
        elif isinstance(model_to_check, (list, tuple)) and len(model_to_check) > 0:
            model_to_check = model_to_check[0]
        else:
            break
    
    if config is None:
        # Fallback: try to compute offset from parallel state
        try:
            pp_rank = parallel_state.get_pipeline_model_parallel_rank()
            pp_size = parallel_state.get_pipeline_model_parallel_world_size()
            if pp_size <= 1:
                return 0
            # Simple uniform layer distribution fallback
            # This is a best-effort heuristic when config is not available
            from megatron.training import get_args
            args = get_args()
            num_layers = getattr(args, 'num_layers', None)
            if num_layers is not None:
                layers_per_stage = num_layers // pp_size
                return pp_rank * layers_per_stage
        except Exception:
            pass
        return 0
    
    # Check if pipeline parallelism is enabled
    pp_size = getattr(config, 'pipeline_model_parallel_size', 1)
    if pp_size <= 1:
        return 0
    
    try:
        offset = get_transformer_layer_offset(config)
        return offset
    except Exception as e:
        logger.warning(f"Failed to get layer offset from config: {e}")
        return 0

try:
    from torch.distributed.fsdp import FullyShardedDataParallel
except Exception:  # pragma: no cover - optional dependency
    FullyShardedDataParallel = None

try:
    from megatron.training import Float16Module
except Exception:  # pragma: no cover - optional dependency
    Float16Module = None


@dataclass
class UnwrapResult:
    model: nn.Module
    wrappers: List[str]
    has_fsdp_like: bool


def _is_log_leader() -> bool:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return True
    return torch.distributed.get_rank() == 0


def _unwrap_model_for_layers(model: nn.Module) -> UnwrapResult:
    """Unwrap common wrappers while detecting unsupported FSDP-like modules."""

    seen = set()
    wrappers: List[str] = []
    has_fsdp_like = False

    # Support list/tuple containers by taking the first element
    if isinstance(model, (list, tuple)):
        model = model[0] if len(model) > 0 else model

    while True:
        if id(model) in seen:
            break
        seen.add(id(model))

        changed = False

        if FullyShardedDataParallel is not None and isinstance(model, FullyShardedDataParallel):
            wrappers.append(type(model).__name__)
            has_fsdp_like = True
            break

        if Float16Module is not None and isinstance(model, Float16Module):
            wrappers.append(type(model).__name__)
            if hasattr(model, "module"):
                model = model.module
                changed = True

        if isinstance(model, DistributedDataParallel):
            wrappers.append(type(model).__name__)
            if hasattr(model, "module"):
                model = model.module
                changed = True

        # Generic .module wrapper unwrapping for future wrappers that follow the
        # common contract but are not explicitly handled above.
        handled = []
        if Float16Module is not None:
            handled.append(Float16Module)
        handled.append(DistributedDataParallel)

        if not changed and hasattr(model, "module") and not isinstance(model, tuple(handled)):
            wrappers.append(type(model).__name__)
            model = model.module
            changed = True

        if not changed:
            break

    return UnwrapResult(model=model, wrappers=wrappers, has_fsdp_like=has_fsdp_like)


def unwrap_model_for_migration(model: nn.Module) -> nn.Module:
    """Return an unwrapped base model for migration mapping and execution.

    The returned model is free of common training wrappers (DDP, Float16Module,
    generic ``.module`` containers, etc.) so that parameter FQNs are stable and
    consistent between the planner and executor. FSDP/flatten wrappers are
    explicitly rejected.
    """

    unwrap = _unwrap_model_for_layers(model)

    if unwrap.has_fsdp_like:
        raise RuntimeError(
            "[MIG_MAP] FSDP / parameter flatten wrappers are not supported by state migration mapping. "
            f"Wrapped with: {', '.join(unwrap.wrappers)}"
        )

    base_model = unwrap.model
    _find_layer_container(base_model)
    return base_model


def _find_layer_container(model: nn.Module) -> Tuple[object, str, int]:
    """Locate a countable layer container on the unwrapped model."""

    def safe_get(obj, attr):
        return getattr(obj, attr, None) if obj is not None else None

    candidates = [
        ("decoder.layers", lambda m: safe_get(safe_get(m, "decoder"), "layers")),
        (
            "language_model.encoder.layers",
            lambda m: safe_get(safe_get(safe_get(m, "language_model"), "encoder"), "layers"),
        ),
        ("transformer.layers", lambda m: safe_get(safe_get(m, "transformer"), "layers")),
        ("layers", lambda m: safe_get(m, "layers")),
    ]

    for path, getter in candidates:
        try:
            container = getter(model)
        except Exception:
            continue
        if container is None:
            continue
        if not hasattr(container, "__len__"):
            continue

        num_layers = len(container)
        if num_layers <= 0:
            continue

        return container, path, num_layers

    raise RuntimeError(
        "[MIG_MAP] Model structure incompatible with migration mapping. "
        "Expected one of: decoder.layers, language_model.encoder.layers, "
        "transformer.layers, or layers on the unwrapped model. "
        f"Model type: {type(model).__name__}"
    )


def _infer_param_prefix(used_path: str, sample_params: Iterable[Tuple[str, nn.Parameter]]) -> str:
    path_segments = used_path.split(".")

    for name, _ in sample_params:
        parts = name.split(".")
        for i in range(len(parts) - len(path_segments) + 1):
            if parts[i : i + len(path_segments)] == path_segments:
                prefix = ".".join(parts[: i + len(path_segments)])
                if _is_log_leader():
                    logger.debug(
                        "[MIG_MAP] Inferred param prefix '%s' from sample '%s' (used_path='%s')",
                        prefix,
                        name,
                        used_path,
                    )
                return prefix

    raise RuntimeError(
        f"[MIG_MAP] Failed to infer param prefix for used_path={used_path}; "
        "no sample parameter names contained this path segment."
    )


def _validate_param_prefix(used_path: str, param_prefix: str, params: Iterable[Tuple[str, nn.Parameter]]):
    path_segments = used_path.split(".")
    for name, _ in params:
        parts = name.split(".")
        for i in range(len(parts) - len(path_segments) + 1):
            if parts[i : i + len(path_segments)] == path_segments:
                actual_prefix = ".".join(parts[: i + len(path_segments)])
                if actual_prefix != param_prefix:
                    raise RuntimeError(
                        f"[MIG_MAP] Inconsistent param prefix for used_path={used_path}. "
                        f"Expected '{param_prefix}', found name='{name}', actual_prefix='{actual_prefix}'. "
                        "Usually indicates nested wrappers with different naming."
                    )
                break


def _build_layer_mapping_from_params(
    num_layers: int,
    used_path: str,
    param_prefix: str,
    params: Iterable[Tuple[str, nn.Parameter]],
) -> Dict[int, List[Tuple[str, nn.Parameter]]]:
    layer_to_params: Dict[int, List[Tuple[str, nn.Parameter]]] = {i: [] for i in range(num_layers)}
    param_id_to_layer: Dict[int, int] = {}

    non_indexable_count = 0
    checked_count = 0

    for name, param in params:
        if not name.startswith(param_prefix + "."):
            continue

        suffix = name[len(param_prefix) + 1 :]
        parts = suffix.split(".")

        checked_count += 1
        try:
            layer_idx = int(parts[0])
        except ValueError:
            non_indexable_count += 1
            continue

        if layer_idx < 0 or layer_idx >= num_layers:
            raise RuntimeError(
                f"[MIG_MAP] Parameter '{name}' has layer index {layer_idx}, "
                f"but container size is {num_layers} (used_path={used_path})."
            )

        pid = id(param)
        if pid in param_id_to_layer and param_id_to_layer[pid] != layer_idx:
            prev_layer = param_id_to_layer[pid]
            raise RuntimeError(
                f"[MIG_MAP] Shared parameter detected between layers {prev_layer} and {layer_idx}: "
                f"name='{name}'. Shared weights are not supported by migration mapping."
            )
        param_id_to_layer[pid] = layer_idx

        layer_to_params[layer_idx].append((name, param))

    if checked_count > 0 and non_indexable_count / checked_count > 0.5:
        raise RuntimeError(
            f"[MIG_MAP] Most parameters under prefix '{param_prefix}' do not contain a numeric layer index. "
            "This looks like a flattened (e.g., FSDP/FlatParameter) or non-layered parameter layout."
        )

    empty_layers = [i for i, ps in layer_to_params.items() if not ps]
    if empty_layers:
        raise RuntimeError(
            f"[MIG_MAP] Found empty layers in mapping: {empty_layers} (used_path={used_path}, prefix={param_prefix}). "
            "Please check model structure or adjust the migration mapping."
        )

    return layer_to_params


def _dump_layer_mapping(raw_model: nn.Module) -> Dict[int, List[Tuple[str, nn.Parameter]]]:
    """Build a mapping from layer index to parameters.

    The mapping is derived from parameter FQNs and layer container length. It
    deliberately fails fast on unsupported structures such as FSDP flattening,
    missing indices, or prefix inconsistencies.
    """

    model_unwrapped = unwrap_model_for_migration(raw_model)

    _, used_path, num_layers = _find_layer_container(model_unwrapped)

    params = list(model_unwrapped.named_parameters())
    if not params:
        raise RuntimeError("[MIG_MAP] No parameters found on the model; cannot build layer mapping.")

    param_prefix = _infer_param_prefix(used_path, params)
    _validate_param_prefix(used_path, param_prefix, params)

    if _is_log_leader():
        logger.debug(
            "[MIG_MAP] Using param prefix '%s' for used_path='%s'", param_prefix, used_path
        )

    layer_to_params = _build_layer_mapping_from_params(
        num_layers=num_layers,
        used_path=used_path,
        param_prefix=param_prefix,
        params=params,
    )

    if _is_log_leader():
        logger.debug(
            "[MIG_MAP] Built layer mapping for %d layers (used_path='%s', prefix='%s')",
            num_layers,
            used_path,
            param_prefix,
        )

    return layer_to_params


def iter_layer_params_from_mapping(
    raw_model: nn.Module,
    layer_offset: Optional[int] = None,
) -> Iterator[Tuple[int, str, torch.nn.Parameter]]:
    """Yield (global_layer_idx, name, param) tuples based on the derived mapping.
    
    Args:
        raw_model: The model to extract layer parameters from.
        layer_offset: Optional explicit layer offset. If None, automatically
                      computed from the model's TransformerConfig.
    
    Yields:
        (global_layer_idx, param_name, param) tuples where global_layer_idx is
        the layer's position in the full model (not just this PP stage).
    """
    if layer_offset is None:
        layer_offset = _get_layer_offset_from_model(raw_model)
    
    layer_to_params = _dump_layer_mapping(raw_model)
    for local_layer_idx in sorted(layer_to_params.keys()):
        global_layer_idx = local_layer_idx + layer_offset
        for name, param in layer_to_params[local_layer_idx]:
            if not param.requires_grad:
                continue
            yield global_layer_idx, name, param


"""Unified route plan builder for dynamic topology transitions.

This module provides a unified abstraction for building RoutePlan instances,
consolidating the logic that was previously scattered across orchestrator
and hotswap modules. It supports two strategies:

1. HomogeneousStrategy: For planned topology transitions (PP/TP/DP changes)
2. RecoveryStrategy: For fault recovery scenarios with reduced world size

The unified builder ensures:
- Consistent RoutePlan construction across all scenarios
- Single point of contract enforcement (field validation, structure)
- Easier maintenance when RoutePlan schema changes
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING, Union

from .route_plan import RoutePlan
from .snapshot import ParallelTopologySnapshot

if TYPE_CHECKING:
    from .heterogeneous_pipeline import HeterogeneousRoutePlan

logger = logging.getLogger(__name__)

# Type alias for unified plan output
RoutePlanOutput = Union[RoutePlan, "HeterogeneousRoutePlan"]


@dataclass
class HomogeneousSpec:
    """Specification for homogeneous topology transition."""
    pp_size: int
    tp_size: Optional[int] = None
    dp_size: Optional[int] = None
    topo_id: Optional[str] = None


@dataclass
class RecoverySpec:
    """Specification for fault recovery topology transition."""
    alive_ranks: Tuple[int, ...]
    new_world_size: int
    target_pp_size: int
    target_tp_size: int = 1
    target_dp_size: Optional[int] = None
    topo_id: Optional[str] = None


@dataclass
class PrebuiltSpec:
    """Specification wrapping a pre-built route plan."""
    route_plan: RoutePlanOutput
    grad_sync_plan: Optional[object] = None


# Union type for all build specifications
BuildSpec = Union[HomogeneousSpec, RecoverySpec, PrebuiltSpec]


class RoutePlanBuildStrategy(ABC):
    """Abstract base class for route plan building strategies."""

    @abstractmethod
    def build(self, spec: BuildSpec, context: "BuildContext") -> RoutePlanOutput:
        """Build a RoutePlan from the given specification and context."""
        raise NotImplementedError


@dataclass
class BuildContext:
    """Context for route plan building, containing shared state and utilities."""
    old_snapshot: Optional[ParallelTopologySnapshot] = None
    world_size: Optional[int] = None
    training_ranks: Optional[Tuple[int, ...]] = None

    def get_training_ranks(self) -> Tuple[int, ...]:
        """Get training ranks, deriving from snapshot if not provided."""
        if self.training_ranks is not None:
            return self.training_ranks
        if self.old_snapshot is not None:
            return tuple(_collect_training_ranks(self.old_snapshot))
        if self.world_size is not None:
            return tuple(range(self.world_size))
        raise ValueError("Cannot determine training ranks: no snapshot, ranks, or world_size")


class HomogeneousStrategy(RoutePlanBuildStrategy):
    """Strategy for building RoutePlan for planned homogeneous transitions."""

    def build(self, spec: BuildSpec, context: BuildContext) -> RoutePlan:
        if not isinstance(spec, HomogeneousSpec):
            raise TypeError(f"HomogeneousStrategy requires HomogeneousSpec, got {type(spec)}")

        training_ranks = list(context.get_training_ranks())
        world_size = len(training_ranks)

        # Determine target sizes
        old_tp_size = 1
        if context.old_snapshot is not None:
            old_tp_size = context.old_snapshot.mpu_tensor_model_parallel_world_size or 1

        new_pp_size = spec.pp_size
        new_tp_size = spec.tp_size if spec.tp_size is not None else old_tp_size
        if new_tp_size <= 0:
            raise ValueError("tp_size must be positive")

        # Auto-derive DP size if not specified
        if spec.dp_size is None:
            if world_size % (new_pp_size * new_tp_size) != 0:
                raise ValueError(
                    f"world_size ({world_size}) is not divisible by "
                    f"new_pp_size ({new_pp_size}) * new_tp_size ({new_tp_size})"
                )
            new_dp_size = world_size // (new_pp_size * new_tp_size)
        else:
            new_dp_size = spec.dp_size
            expected = new_pp_size * new_tp_size * new_dp_size
            if expected != world_size:
                raise ValueError(
                    f"dp_size={new_dp_size} mismatches world_size ({world_size}) "
                    f"for pp_size={new_pp_size}, tp_size={new_tp_size}"
                )

        topo_id = spec.topo_id or f"pp_{new_pp_size}"
        return _build_route_plan_from_grid(
            training_ranks=training_ranks,
            pp_size=new_pp_size,
            tp_size=new_tp_size,
            dp_size=new_dp_size,
            topo_id=topo_id,
        )


class RecoveryStrategy(RoutePlanBuildStrategy):
    """Strategy for building RoutePlan for fault recovery scenarios."""

    def build(self, spec: BuildSpec, context: BuildContext) -> RoutePlan:
        if not isinstance(spec, RecoverySpec):
            raise TypeError(f"RecoveryStrategy requires RecoverySpec, got {type(spec)}")

        alive_ranks = list(spec.alive_ranks)
        new_world_size = spec.new_world_size

        if len(alive_ranks) != new_world_size:
            raise ValueError(
                f"alive_ranks count ({len(alive_ranks)}) != new_world_size ({new_world_size})"
            )

        new_pp_size = spec.target_pp_size
        new_tp_size = spec.target_tp_size

        # Auto-derive DP size if not specified
        if spec.target_dp_size is None:
            if new_world_size % (new_pp_size * new_tp_size) != 0:
                raise ValueError(
                    f"new_world_size ({new_world_size}) is not divisible by "
                    f"pp_size ({new_pp_size}) * tp_size ({new_tp_size})"
                )
            new_dp_size = new_world_size // (new_pp_size * new_tp_size)
        else:
            new_dp_size = spec.target_dp_size

        topo_id = spec.topo_id or f"recovery_pp_{new_pp_size}"
        # Use contiguous new rank indices (0..new_world_size-1)
        return _build_route_plan_from_grid(
            training_ranks=list(range(new_world_size)),
            pp_size=new_pp_size,
            tp_size=new_tp_size,
            dp_size=new_dp_size,
            topo_id=topo_id,
        )


class PrebuiltStrategy(RoutePlanBuildStrategy):
    """Strategy for passing through pre-built route plans."""

    def build(self, spec: BuildSpec, context: BuildContext) -> RoutePlanOutput:
        if not isinstance(spec, PrebuiltSpec):
            raise TypeError(f"PrebuiltStrategy requires PrebuiltSpec, got {type(spec)}")
        return spec.route_plan


class RoutePlanBuilder:
    """Unified entry point for building RoutePlan instances.

    This class consolidates the logic for building route plans across different
    scenarios (planned transitions, fault recovery, pre-built plans). It provides
    a single entry point that ensures consistent construction and validation.

    Usage:
        # For planned transitions
        builder = RoutePlanBuilder()
        plan = builder.build_homogeneous(
            old_snapshot=current_snapshot,
            pp_size=4, tp_size=2, dp_size=2
        )

        # For fault recovery
        plan = builder.build_recovery(
            alive_ranks=(0, 1, 2, 3, 5, 6, 7),  # rank 4 is dead
            new_world_size=7,
            target_pp_size=2, target_tp_size=1
        )

        # For pre-built plans (heterogeneous)
        plan = builder.build_prebuilt(route_plan=het_plan)
    """

    def __init__(self):
        self._strategies: Dict[type, RoutePlanBuildStrategy] = {
            HomogeneousSpec: HomogeneousStrategy(),
            RecoverySpec: RecoveryStrategy(),
            PrebuiltSpec: PrebuiltStrategy(),
        }

    def build(self, spec: BuildSpec, context: Optional[BuildContext] = None) -> RoutePlanOutput:
        """Build a RoutePlan from the given specification.

        Args:
            spec: Build specification (HomogeneousSpec, RecoverySpec, or PrebuiltSpec)
            context: Optional build context with snapshot and world info

        Returns:
            RoutePlan or HeterogeneousRoutePlan instance

        Raises:
            TypeError: If spec type is not recognized
            ValueError: If spec parameters are invalid
        """
        strategy = self._strategies.get(type(spec))
        if strategy is None:
            raise TypeError(f"Unknown spec type: {type(spec)}")

        ctx = context or BuildContext()
        plan = strategy.build(spec, ctx)
        plan.validate()
        return plan

    def build_homogeneous(
        self,
        old_snapshot: Optional[ParallelTopologySnapshot] = None,
        pp_size: int = 1,
        tp_size: Optional[int] = None,
        dp_size: Optional[int] = None,
        topo_id: Optional[str] = None,
        training_ranks: Optional[Tuple[int, ...]] = None,
        world_size: Optional[int] = None,
    ) -> RoutePlan:
        """Build a RoutePlan for homogeneous topology transition.

        Args:
            old_snapshot: Current topology snapshot (for deriving ranks and old sizes)
            pp_size: Target pipeline parallel size
            tp_size: Target tensor parallel size (None = keep from snapshot or default 1)
            dp_size: Target data parallel size (None = auto-derive from world_size)
            topo_id: Optional topology identifier
            training_ranks: Explicit training ranks (overrides snapshot)
            world_size: Explicit world size (overrides snapshot)

        Returns:
            RoutePlan for the new topology
        """
        spec = HomogeneousSpec(
            pp_size=pp_size,
            tp_size=tp_size,
            dp_size=dp_size,
            topo_id=topo_id,
        )
        context = BuildContext(
            old_snapshot=old_snapshot,
            training_ranks=training_ranks,
            world_size=world_size,
        )
        result = self.build(spec, context)
        assert isinstance(result, RoutePlan)
        return result

    def build_recovery(
        self,
        alive_ranks: Tuple[int, ...],
        new_world_size: int,
        target_pp_size: int,
        target_tp_size: int = 1,
        target_dp_size: Optional[int] = None,
        topo_id: Optional[str] = None,
    ) -> RoutePlan:
        """Build a RoutePlan for fault recovery scenario.

        Args:
            alive_ranks: Tuple of ranks that survived the failure (old rank numbers)
            new_world_size: New world size after recovery (should equal len(alive_ranks))
            target_pp_size: Target pipeline parallel size for recovery
            target_tp_size: Target tensor parallel size (default 1)
            target_dp_size: Target data parallel size (None = auto-derive)
            topo_id: Optional topology identifier

        Returns:
            RoutePlan for the recovery topology
        """
        spec = RecoverySpec(
            alive_ranks=alive_ranks,
            new_world_size=new_world_size,
            target_pp_size=target_pp_size,
            target_tp_size=target_tp_size,
            target_dp_size=target_dp_size,
            topo_id=topo_id,
        )
        context = BuildContext(world_size=new_world_size)
        result = self.build(spec, context)
        assert isinstance(result, RoutePlan)
        return result

    def build_prebuilt(
        self,
        route_plan: RoutePlanOutput,
        grad_sync_plan: Optional[object] = None,
    ) -> RoutePlanOutput:
        """Pass through a pre-built route plan with validation.

        Args:
            route_plan: Pre-built RoutePlan or HeterogeneousRoutePlan
            grad_sync_plan: Optional gradient sync plan for heterogeneous

        Returns:
            The validated route plan
        """
        spec = PrebuiltSpec(route_plan=route_plan, grad_sync_plan=grad_sync_plan)
        return self.build(spec, BuildContext())


# ============================================================================
# Internal helpers
# ============================================================================

def _collect_training_ranks(snapshot: ParallelTopologySnapshot) -> List[int]:
    """Collect all training ranks from a snapshot."""
    if snapshot.rank_to_stage:
        return sorted(snapshot.rank_to_stage.keys())
    if snapshot.pipeline_global_ranks:
        flat: List[int] = []
        val = snapshot.pipeline_global_ranks
        if isinstance(val, dict):
            for ranks in val.values():
                if isinstance(ranks, (list, tuple, set)):
                    flat.extend(ranks)
                elif ranks is not None:
                    flat.append(ranks)
        else:
            for item in val:
                if isinstance(item, (list, tuple, set)):
                    flat.extend(item)
                elif item is not None:
                    flat.append(item)
        return sorted(set(flat))
    if snapshot.root_training_group_ranks:
        return sorted(snapshot.root_training_group_ranks)
    return []


def _build_route_plan_from_grid(
    training_ranks: List[int],
    pp_size: int,
    tp_size: int,
    dp_size: int,
    topo_id: str,
) -> RoutePlan:
    """Build a RoutePlan from a rank grid layout.

    This is the unified core logic for constructing RoutePlan instances,
    ensuring consistent field population across all build strategies.

    Args:
        training_ranks: List of global ranks participating in training
        pp_size: Pipeline parallel size
        tp_size: Tensor parallel size
        dp_size: Data parallel size
        topo_id: Topology identifier

    Returns:
        RoutePlan with all required fields populated
    """
    world_size = len(training_ranks)
    expected = pp_size * tp_size * dp_size
    if expected != world_size:
        raise ValueError(
            f"Grid size mismatch: pp*tp*dp = {pp_size}*{tp_size}*{dp_size} = {expected}, "
            f"but world_size = {world_size}"
        )

    # Rank indexing: rank_at(dp, pp, tp) = training_ranks[dp * (pp_size * tp_size) + pp * tp_size + tp]
    def rank_at(dp: int, pp: int, tp: int) -> int:
        idx = dp * (pp_size * tp_size) + pp * tp_size + tp
        return training_ranks[idx]

    # Build PP stage ranks: stage -> [ranks in this stage]
    pp_stage_ranks: Dict[int, List[int]] = {}
    for pp in range(pp_size):
        stage_ranks: List[int] = []
        for dp in range(dp_size):
            for tp in range(tp_size):
                stage_ranks.append(rank_at(dp, pp, tp))
        pp_stage_ranks[pp] = stage_ranks

    # Build DP groups: fixed (stage, tp) across all dp replicas
    dp_groups: List[List[int]] = []
    for pp in range(pp_size):
        for tp in range(tp_size):
            group = [rank_at(dp, pp, tp) for dp in range(dp_size)]
            dp_groups.append(group)

    # Build TP groups: fixed (dp, stage) across tp shards
    tp_groups: List[List[int]] = []
    for dp in range(dp_size):
        for pp in range(pp_size):
            group = [rank_at(dp, pp, tp) for tp in range(tp_size)]
            tp_groups.append(group)

    # Build PP edges: linear pipeline
    pp_edges: List[Tuple[int, int]] = [(i, i + 1) for i in range(pp_size - 1)]

    return RoutePlan(
        topo_id=topo_id,
        pp_stage_ranks=pp_stage_ranks,
        pp_edges=pp_edges,
        dp_groups=dp_groups,
        tp_groups=tp_groups,
    )


# ============================================================================
# Module-level convenience functions
# ============================================================================

_default_builder: Optional[RoutePlanBuilder] = None


def get_route_plan_builder() -> RoutePlanBuilder:
    """Get or create the default RoutePlanBuilder singleton."""
    global _default_builder
    if _default_builder is None:
        _default_builder = RoutePlanBuilder()
    return _default_builder


def build_route_plan(
    spec: BuildSpec,
    context: Optional[BuildContext] = None,
) -> RoutePlanOutput:
    """Build a RoutePlan using the default builder.

    This is the primary entry point for building route plans. It supports
    all three scenarios via the spec parameter:

    - HomogeneousSpec: Planned topology transitions
    - RecoverySpec: Fault recovery scenarios
    - PrebuiltSpec: Pre-built heterogeneous plans

    Args:
        spec: Build specification
        context: Optional build context

    Returns:
        RoutePlan or HeterogeneousRoutePlan
    """
    return get_route_plan_builder().build(spec, context)


def build_homogeneous_route_plan(
    old_snapshot: Optional[ParallelTopologySnapshot] = None,
    pp_size: int = 1,
    tp_size: Optional[int] = None,
    dp_size: Optional[int] = None,
    topo_id: Optional[str] = None,
    training_ranks: Optional[Tuple[int, ...]] = None,
    world_size: Optional[int] = None,
) -> RoutePlan:
    """Build a RoutePlan for homogeneous topology transition.

    Convenience wrapper around RoutePlanBuilder.build_homogeneous().
    """
    return get_route_plan_builder().build_homogeneous(
        old_snapshot=old_snapshot,
        pp_size=pp_size,
        tp_size=tp_size,
        dp_size=dp_size,
        topo_id=topo_id,
        training_ranks=training_ranks,
        world_size=world_size,
    )


def build_recovery_route_plan(
    alive_ranks: Tuple[int, ...],
    new_world_size: int,
    target_pp_size: int,
    target_tp_size: int = 1,
    target_dp_size: Optional[int] = None,
    topo_id: Optional[str] = None,
) -> RoutePlan:
    """Build a RoutePlan for fault recovery.

    Convenience wrapper around RoutePlanBuilder.build_recovery().
    """
    return get_route_plan_builder().build_recovery(
        alive_ranks=alive_ranks,
        new_world_size=new_world_size,
        target_pp_size=target_pp_size,
        target_tp_size=target_tp_size,
        target_dp_size=target_dp_size,
        topo_id=topo_id,
    )

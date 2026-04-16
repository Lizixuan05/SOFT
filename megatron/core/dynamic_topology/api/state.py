# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""State container for dynamic topology transitions.

This module defines the state dataclass that tracks the current status of
topology transitions, including timing information and migration results.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from enum import Enum, auto
from typing import Any, Dict, Optional

from ..snapshot import ParallelTopologySnapshot


class TransitionPhase(Enum):
    """Phases of a topology transition."""
    IDLE = auto()
    PREPARING = auto()
    MIGRATING = auto()
    COMMITTING = auto()
    REBUILDING = auto()
    FINALIZING = auto()
    COMPLETED = auto()
    FAILED = auto()
    ROLLED_BACK = auto()


@dataclass
class TransitionTiming:
    """Timing information for transition phases."""
    phase_a_prepare: float = 0.0
    state_migration: float = 0.0
    phase_c_commit: float = 0.0
    model_optimizer_rebuild: float = 0.0
    dataloader_rebuild: float = 0.0
    ddp_update: float = 0.0
    final_sync: float = 0.0
    total: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary."""
        return asdict(self)

    def summary(self) -> str:
        """Generate summary string."""
        lines = [
            f"  Phase A (Prepare): {self.phase_a_prepare:.4f}s",
            f"  State Migration: {self.state_migration:.4f}s",
            f"  Phase C (Commit): {self.phase_c_commit:.4f}s",
            f"  Model+Optimizer Rebuild: {self.model_optimizer_rebuild:.4f}s",
            f"  Dataloader Rebuild: {self.dataloader_rebuild:.4f}s",
            f"  DDP Update: {self.ddp_update:.4f}s",
            f"  Final Sync: {self.final_sync:.4f}s",
            f"  Total: {self.total:.4f}s",
        ]
        return "\n".join(lines)


@dataclass
class DynamicTopologyState:
    """State container for dynamic topology transitions.

    This class maintains the current state of the topology transition process,
    including phase tracking, timing information, and references to snapshots.
    It provides a clean interface for querying and updating transition state.

    Attributes:
        initialized: Whether infrastructure has been initialized.
        initial_topo_registered: Whether initial topology is registered.
        triggered: Whether transition has been triggered.
        phase: Current phase of the transition.
        current_snapshot: Current active topology snapshot.
        next_snapshot: Next topology snapshot (during transition).
        migration_result: Result of state migration.
        timing: Timing information for phases.
        error: Error message if transition failed.
        trigger_iteration: Iteration at which transition was triggered.
    """

    # Initialization state
    initialized: bool = False
    initial_topo_registered: bool = False

    # Transition state
    triggered: bool = False
    phase: TransitionPhase = TransitionPhase.IDLE
    pending_transition: bool = False
    executing_transition: bool = False

    # Topology references (not serialized)
    current_snapshot: Optional[ParallelTopologySnapshot] = field(default=None, repr=False)
    next_snapshot: Optional[ParallelTopologySnapshot] = field(default=None, repr=False)

    # Migration result (not serialized)
    migration_result: Optional[Any] = field(default=None, repr=False)

    # Timing information
    timing: TransitionTiming = field(default_factory=TransitionTiming)

    # Error tracking
    error: Optional[str] = None
    trigger_iteration: Optional[int] = None
    topology_version: int = 0

    # Internal timestamps
    _phase_start_time: float = field(default=0.0, repr=False)

    def mark_phase_start(self, phase: TransitionPhase) -> None:
        """Mark the start of a transition phase."""
        self.phase = phase
        self._phase_start_time = time.time()

    def mark_phase_end(self) -> float:
        """Mark the end of current phase, return elapsed time."""
        elapsed = time.time() - self._phase_start_time
        return elapsed

    def next_topology_id(self, prefix: str = "topology") -> str:
        """Generate a monotonic topology identifier with the given prefix."""
        self.topology_version += 1
        return f"{prefix}@{self.topology_version}"

    def is_in_transition(self) -> bool:
        """Check if a transition is currently in progress."""
        return self.phase not in (
            TransitionPhase.IDLE,
            TransitionPhase.COMPLETED,
            TransitionPhase.FAILED,
            TransitionPhase.ROLLED_BACK,
        )

    def can_trigger(self) -> bool:
        """Check if a new transition can be triggered."""
        return (
            self.initialized
            and self.initial_topo_registered
            and not self.triggered
            and not self.pending_transition
            and not self.executing_transition
            and self.phase == TransitionPhase.IDLE
        )

    def reset_for_new_transition(self) -> None:
        """Reset state for a new transition (after completion)."""
        self.phase = TransitionPhase.IDLE
        self.pending_transition = False
        self.executing_transition = False
        self.next_snapshot = None
        self.migration_result = None
        self.timing = TransitionTiming()
        self.error = None
        self._phase_start_time = 0.0
        # Note: triggered remains True to prevent re-triggering

    def to_dict(self) -> Dict[str, Any]:
        """Serialize state to dictionary (excluding non-serializable fields)."""
        return {
            'initialized': self.initialized,
            'initial_topo_registered': self.initial_topo_registered,
            'triggered': self.triggered,
            'phase': self.phase.name,
            'pending_transition': self.pending_transition,
            'executing_transition': self.executing_transition,
            'timing': self.timing.to_dict(),
            'error': self.error,
            'trigger_iteration': self.trigger_iteration,
            'topology_version': self.topology_version,
        }

    def to_json(self) -> str:
        """Serialize state to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DynamicTopologyState':
        """Create state from dictionary."""
        state = cls()
        state.initialized = data.get('initialized', False)
        state.initial_topo_registered = data.get('initial_topo_registered', False)
        state.triggered = data.get('triggered', False)
        state.phase = TransitionPhase[data.get('phase', 'IDLE')]
        state.pending_transition = data.get('pending_transition', False)
        state.executing_transition = data.get('executing_transition', False)
        if 'timing' in data:
            state.timing = TransitionTiming(**data['timing'])
        state.error = data.get('error')
        state.trigger_iteration = data.get('trigger_iteration')
        state.topology_version = data.get('topology_version', 0)
        return state

"""Thread-safe topology registry for managing active and next topologies.

This module provides a singleton registry that manages the active and next
Topology snapshots with thread-safe access using RLock.
"""

import logging
from enum import Enum
from threading import RLock
from typing import Optional

from .snapshot import ParallelTopologySnapshot

logger = logging.getLogger(__name__)


class TopologyMode(Enum):
    """State of the topology registry."""

    UNINITIALIZED = "uninitialized"  # No topology installed yet
    STABLE = "stable"  # Only active topology exists
    TRANSITIONING = "transitioning"  # Both active and next exist, ready to switch


class TopologyRegistry:
    """Thread-safe singleton registry for topology snapshots.

    This class manages active and next topology snapshots with proper
    synchronization for concurrent access. It tracks topology generations
    to enable version checking.

    """

    _instance: Optional['TopologyRegistry'] = None
    _instance_lock = RLock()

    def __init__(self):
        """Private constructor. Use get_instance() instead."""
        self._lock = RLock()
        self._active: Optional[ParallelTopologySnapshot] = None
        self._next: Optional[ParallelTopologySnapshot] = None
        self._generation: int = 0
        self._mode: TopologyMode = TopologyMode.UNINITIALIZED

    @classmethod
    def get_instance(cls) -> 'TopologyRegistry':
        """Get or create the singleton registry instance."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = TopologyRegistry()
        return cls._instance

    @classmethod
    def reset_instance(cls):
        """Reset the singleton instance (primarily for testing)."""
        with cls._instance_lock:
            cls._instance = None

    def install_initial(self, snapshot: ParallelTopologySnapshot) -> int:
        """Install the initial topology snapshot.

        Args:
            snapshot: The initial topology snapshot.

        Returns:
            The generation number (always 0 for initial install).

        Raises:
            RuntimeError: If a topology is already installed.
        """
        with self._lock:
            if self._mode != TopologyMode.UNINITIALIZED:
                raise RuntimeError(
                    f"Cannot install initial topology: registry is in {self._mode.value} mode"
                )

            self._active = snapshot
            self._generation = 0
            self._mode = TopologyMode.STABLE

            return self._generation

    def install_next(self, snapshot: ParallelTopologySnapshot) -> int:
        """Install the next topology snapshot for future activation.

        Args:
            snapshot: The next topology snapshot.

        Returns:
            The next generation number that will be assigned upon activation.

        Raises:
            RuntimeError: If no active topology exists or next is already installed.
        """
        with self._lock:
            if self._mode == TopologyMode.UNINITIALIZED:
                raise RuntimeError(
                    "Cannot install next topology: no active topology exists. "
                    "Use install_initial() first."
                )

            if self._mode == TopologyMode.TRANSITIONING:
                raise RuntimeError(
                    "Cannot install next topology: a next topology is already installed. "
                    "Call activate_next() first."
                )

            self._next = snapshot
            self._mode = TopologyMode.TRANSITIONING
            next_generation = self._generation + 1

            return next_generation

    def activate_next(self) -> int:
        """Activate the next topology, making it the active one.

        Returns:
            The new generation number.

        Raises:
            RuntimeError: If no next topology is installed.
        """
        with self._lock:
            if self._mode != TopologyMode.TRANSITIONING:
                raise RuntimeError(
                    f"Cannot activate next topology: registry is in {self._mode.value} mode. "
                    "Use install_next() first."
                )

            self._active = self._next
            self._next = None
            self._generation += 1
            self._mode = TopologyMode.STABLE

            return self._generation

    def active(self) -> Optional[ParallelTopologySnapshot]:
        """Get the current active topology snapshot.

        Returns:
            The active snapshot, or None if uninitialized.
        """
        with self._lock:
            return self._active

    def next(self) -> Optional[ParallelTopologySnapshot]:
        """Get the next topology snapshot (if installed).

        Returns:
            The next snapshot, or None if not installed.
        """
        with self._lock:
            return self._next

    def generation(self) -> int:
        """Get the current generation number.

        The generation increments each time activate_next() is called.

        Returns:
            The current generation number.
        """
        with self._lock:
            return self._generation

    def is_initialized(self) -> bool:
        """Check if the registry has an active topology.

        Returns:
            True if initialized, False otherwise.
        """
        with self._lock:
            return self._mode != TopologyMode.UNINITIALIZED

    def has_next(self) -> bool:
        """Check if a next topology is installed.

        Returns:
            True if next topology exists, False otherwise.
        """
        with self._lock:
            return self._next is not None

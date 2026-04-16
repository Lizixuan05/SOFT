"""Fault tolerance module for Manager-Agent-Trainer (MAT) architecture.

This module provides fault tolerance capabilities for distributed training:
- Global Manager: Monitors all agents, detects failures, coordinates recovery
- Local Agent: Manages local trainer process, sends heartbeats, handles reconfig
- Trainer Wrapper: Handles graceful reconfiguration, destroys and reinits process groups
"""

from .protocol import (
    MessageType,
    AckPhase,
    ReconfigMode,
    HelloMessage,
    HeartbeatMessage,
    AckMessage,
    TrainerExitMessage,
    ReconfigMessage,
    encode_message,
    decode_message,
)
from .topology_calculator import (
    TopologyConfig,
    TopologyCalculator,
    ReconfigPlan,
)
from .trainer_wrapper import (
    wrap_pretrain_for_fault_tolerance,
    is_reconfig_pending,
)
from .repair_coordinator import RepairCoordinator

__all__ = [
    # Protocol
    "MessageType",
    "AckPhase",
    "ReconfigMode",
    "HelloMessage",
    "HeartbeatMessage",
    "AckMessage",
    "TrainerExitMessage",
    "ReconfigMessage",
    "encode_message",
    "decode_message",
    # Topology
    "TopologyConfig",
    "TopologyCalculator",
    "ReconfigPlan",
    # Trainer wrapper
    "wrap_pretrain_for_fault_tolerance",
    "is_reconfig_pending",
    # Seamless failover
    "RepairCoordinator",
]

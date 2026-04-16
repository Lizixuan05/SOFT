"""Communication protocol for Manager-Agent-Trainer architecture.

This module defines the JSON Line protocol for communication between:
- Agent -> Manager: HELLO, HB (Heartbeat), ACK, TRAINER_EXIT
- Manager -> Agent: RECONFIG

All messages are serialized as single-line JSON objects terminated by newline.
"""

import dataclasses
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Dict, List, Optional, Any, Union

logger = logging.getLogger(__name__)


class MessageType(str, Enum):
    """Message types for Agent-Manager communication."""
    # Agent -> Manager
    HELLO = "HELLO"           # Agent registration
    HB = "HB"                 # Heartbeat
    ACK = "ACK"               # Acknowledgement (for RECONFIG phases)
    TRAINER_EXIT = "TRAINER_EXIT"  # Trainer process exited
    
    # Manager -> Agent
    RECONFIG = "RECONFIG"     # Reconfiguration instruction


class ReconfigMode(str, Enum):
    """Mode for two-phase seamless reconfiguration."""
    DEGRADE_ONLY = "DEGRADE_ONLY"    # Phase-A: survivors rebuild degraded world & resume training
    MERGE_COMMIT = "MERGE_COMMIT"    # Phase-B: full topology restored


class AckPhase(str, Enum):
    """Phases for ACK messages during reconfiguration."""
    DEGRADED_READY = "DEGRADED_READY"        # Survivor entered degraded training world
    REPAIR_READY = "REPAIR_READY"            # Full repair migration finished (stage-1 trainer-coordinated)
    MERGE_DONE = "MERGE_DONE"                # Merge commit completed, full topo restored


# =============================================================================
# Agent -> Manager Messages
# =============================================================================

@dataclass
class HelloMessage:
    """Agent registration when connecting to manager."""
    type: str = field(default=MessageType.HELLO.value, init=False)
    rank: int = 0
    ip: str = ""
    hostname: str = ""
    local_rank: int = 0
    pid: int = 0


@dataclass
class HeartbeatMessage:
    """Periodic heartbeat from agent to manager."""
    type: str = field(default=MessageType.HB.value, init=False)
    rank: int = 0
    trainer_alive: bool = True
    trainer_pid: int = 0


@dataclass
class AckMessage:
    """Acknowledgement for reconfiguration phases."""
    type: str = field(default=MessageType.ACK.value, init=False)
    rank: int = 0
    phase: str = AckPhase.DEGRADED_READY.value
    epoch: int = 0
    success: bool = True
    error: str = ""


@dataclass
class TrainerExitMessage:
    """Sent when trainer process exits."""
    type: str = field(default=MessageType.TRAINER_EXIT.value, init=False)
    rank: int = 0
    exit_code: int = 0
    signal: int = 0
    timestamp: float = field(default_factory=time.time)
    expected: bool = False


# =============================================================================
# Manager -> Agent Messages
# =============================================================================

@dataclass
class ReconfigMessage:
    """Reconfiguration instruction from manager to agents. mode: DEGRADE_ONLY or MERGE_COMMIT."""
    type: str = field(default=MessageType.RECONFIG.value, init=False)
    epoch: int = 0
    dead_ranks: List[int] = field(default_factory=list)
    new_world_size: int = 0
    rank_map: Dict[str, int] = field(default_factory=dict)
    master_addr: str = ""
    master_port: int = 29500
    pp_size: int = 1
    dp_size: int = 1
    pipeline_stages: Optional[List[int]] = None
    microbatch_allocation: Optional[List[int]] = None
    old_pp_size: int = 1
    old_dp_size: int = 1
    old_pipeline_stages: Optional[List[int]] = None
    mode: str = ""
    repair_participants: List[int] = field(default_factory=list)
    repair_type: str = "B"
    route_plan: Optional[Dict[str, Any]] = None


# =============================================================================
# Serialization / Deserialization
# =============================================================================

# Type alias for all message types
Message = Union[
    HelloMessage,
    HeartbeatMessage,
    AckMessage,
    TrainerExitMessage,
    ReconfigMessage,
]

# Mapping from type string to message class
_MESSAGE_CLASSES: Dict[str, type] = {
    MessageType.HELLO.value: HelloMessage,
    MessageType.HB.value: HeartbeatMessage,
    MessageType.ACK.value: AckMessage,
    MessageType.TRAINER_EXIT.value: TrainerExitMessage,
    MessageType.RECONFIG.value: ReconfigMessage,
}


def encode_message(msg: Message) -> bytes:
    """Encode message to JSON Line format (bytes, newline-terminated)."""
    data = asdict(msg)
    return (json.dumps(data) + "\n").encode("utf-8")


def decode_message(data: bytes) -> Message:
    """Decode JSON Line message to message dataclass. Raises ValueError on error."""
    try:
        text = data.decode("utf-8").strip()
        obj = json.loads(text)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"Failed to decode message: {e}") from e
    return decode_message_from_dict(obj)


def decode_message_from_dict(obj: Dict[str, Any]) -> Message:
    """Decode message from dict. Unknown fields dropped for backward compat."""
    msg_type = obj.get("type")
    if msg_type is None:
        raise ValueError("Message missing 'type' field")
    msg_class = _MESSAGE_CLASSES.get(msg_type)
    if msg_class is None:
        raise ValueError(f"Unknown message type: {msg_type}")
    obj_copy = obj.copy()
    obj_copy.pop("type", None)
    known_fields = {f.name for f in dataclasses.fields(msg_class)}
    obj_copy = {k: v for k, v in obj_copy.items() if k in known_fields}
    try:
        return msg_class(**obj_copy)
    except TypeError as e:
        raise ValueError(f"Failed to construct {msg_class.__name__}: {e}") from e


# =============================================================================
# Stream Protocol Helpers
# =============================================================================

class MessageBuffer:
    """Buffer for parsing JSON Line messages from a stream (partial or multiple messages per recv)."""
    
    def __init__(self):
        self._buffer = b""
    
    def feed(self, data: bytes) -> None:
        """Add data to the buffer."""
        self._buffer += data
    
    def get_messages(self) -> List[Message]:
        """Extract all complete newline-terminated messages from buffer."""
        messages = []
        
        while b"\n" in self._buffer:
            line, self._buffer = self._buffer.split(b"\n", 1)
            if line:  # Skip empty lines
                try:
                    msg = decode_message(line)
                    messages.append(msg)
                except ValueError as e:
                    logger.warning(f"Failed to decode message: {e}")
        
        return messages


"""
NOTE: Local Agent <-> Trainer communication was previously file-based under /tmp.
It has been replaced by Unix domain socket IPC (see `megatron.fault_tolerance.ipc`).
"""

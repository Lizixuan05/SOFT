# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

try:
    from packaging.version import Version
except ImportError:
    pass

from .distributed_data_parallel import DistributedDataParallel
from .distributed_data_parallel_config import DistributedDataParallelConfig
from .finalize_model_grads import finalize_model_grads
from .fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
from .torch_fully_sharded_data_parallel import TorchFullyShardedDataParallel
from .torch_fully_sharded_data_parallel_config import TorchFullyShardedDataParallelConfig

# Heterogeneous Pipeline Support
from .heterogeneous_grad_sync import (
    HeterogeneousGradSynchronizer,
    HeterogeneousBucketManager,
    build_heterogeneous_grad_sync_plan,
)
from .heterogeneous_ddp import (
    HeterogeneousDistributedDataParallel,
    create_heterogeneous_ddp,
    should_use_heterogeneous_ddp,
)

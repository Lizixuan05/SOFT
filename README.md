# SOFT: Seamless Online Fault Tolerance for Large-Scale LLM Training

SOFT is a fault-tolerant training system I developed based on [NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM). Its core goal is to transform "global restart triggered by local GPU failures" into "localized online recovery," so throughput and resource utilization can be maintained without terminating the entire training job.

## 1. Project Positioning

- **Functionality**: SOFT provides online fault tolerance for large-scale hybrid-parallel LLM training.
- **Megatron Integration**: It extends Megatron's original training backbone with a fault-tolerance control plane, dynamic topology, and state migration mechanisms.
- **Core Design Principle**: Localized Online Recovery, which constrains both failure impact scope and recovery scope to the affected region.

## 2. Core Contributions Mapped to the Paper

### 2.1 Fault-Tolerance Control Plane (MAT: Manager-Agent-Trainer)

- `megatron/fault_tolerance/manager.py`
- `megatron/fault_tolerance/agent.py`
- `megatron/fault_tolerance/trainer_wrapper.py`
- `megatron/fault_tolerance/protocol.py`
- `megatron/fault_tolerance/repair_coordinator.py`
- `megatron/training/ft_integration.py`
- `scripts/launch_mat_training.py`

### 2.2 Dynamic Topology and Hot Switching (Dual-Topology / Hotswap)

- `megatron/core/dynamic_topology/registry.py`
- `megatron/core/dynamic_topology/runtime.py`
- `megatron/core/dynamic_topology/transition.py`
- `megatron/core/dynamic_topology/hotswap.py`
- `megatron/core/dynamic_topology/builder.py`
- `megatron/core/dynamic_topology/heterogeneous_builder.py`
- `megatron/core/dynamic_topology/heterogeneous_pipeline.py`
- `megatron/core/dynamic_topology/post_commit_steps.py`

### 2.3 State Migration and Recovery Planning (Migration Planner / Rebuild)

- `megatron/core/state_migration/planner.py`
- `megatron/core/state_migration/service.py`
- `megatron/core/state_migration/executor.py`
- `megatron/core/state_migration/rebuild.py`
- `megatron/core/state_migration/topology.py`
- `megatron/core/state_migration/layer_mapping.py`
- `megatron/core/state_migration/state_registry.py`

### 2.4 Heterogeneous Parallel Execution and Gradient Synchronization

- `megatron/core/distributed/heterogeneous_ddp.py`
- `megatron/core/distributed/heterogeneous_grad_sync.py`
- `megatron/core/pipeline_parallel/p2p_communication.py`
- `megatron/core/pipeline_parallel/schedules.py`

### 2.5 Training Entry Point

- `pretrain_gpt_fault_tolerance.py`


## 3. Quick Start

```bash
# Install dependencies
pip install --no-build-isolation megatron-core[mlm,dev]

# Install current repository
pip install --no-build-isolation .[mlm,dev]
```


In a Slurm cluster environment, you can run the SOFT experiment scripts:

```bash
bash scripts/SC/SOFT_3b.sh
```

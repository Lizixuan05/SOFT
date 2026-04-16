# 两个 layer_mapping 模块冲突审阅

## 1. 结论概要

- **存在一处实际冲突**：旧拓扑的 stage↔layer 划分公式与 planning 的 `compute_stage_layer_ranges` 不一致，导致 old/new ownership 边界不同，可能错配迁移任务。
- **存在两处潜在风险**：`num_layers` 双源、planner 回退使用 `parallel_state` 的 `layer_offset`，在拓扑切换后可能不一致。
- **无命名/状态冲突**：两模块无共享全局状态或符号，不会直接冲突。

---

## 2. 实际冲突：Stage–Layer 划分公式不一致

### 2.1 两处公式


| 位置                                                  | 公式                                                               | 示例 num_layers=10, pp=3 |
| --------------------------------------------------- | ---------------------------------------------------------------- | ---------------------- |
| `planning/layer_mapping.compute_stage_layer_ranges` | `layers_per_stage = num_layers // pp_size`，余数摊到前若干 stage         | (0,4), (4,7), (7,10)   |
| `trainer_wrapper._build_old_snapshot_metadata`      | `per_stage = ceil(num_layers/depth)`，每 stage 固定 `per_stage` 直到结尾 | (0,4), (4,8), (8,10)   |


### 2.2 影响

- **old_ownership** 用 `_build_old_snapshot_metadata` 的 `stage_layer_ranges`（ceil 划分）。
- **new_ownership** 用 `topology.build_layer_ownership(next_snapshot, num_layers)`，内部对同构 PP 用 `compute_stage_layer_ranges`（余数摊到前 stage）。
- 边界处同一 layer 在 old/new 可能属于不同 logical_stage，planner 会按「层迁移」生成任务；若公式不一致，可能多迁/少迁或发错 rank。

### 2.3 修复建议

旧拓扑的每管线的 stage_layer_ranges 应与 `compute_stage_layer_ranges` 一致。在 `_build_old_snapshot_metadata` 中，对每个 pipeline 使用 `compute_stage_layer_ranges(num_layers, depth)` 生成 `(pipe, stage) -> (start, end)`，再写入 `stage_layer_ranges`，避免自研 ceil 公式。

---

## 3. 潜在风险

### 3.1 num_layers 双源

- **拓扑侧**：`num_layers` 来自 `args.num_layers` / `encoder_num_layers`，用于 `build_layer_ownership`、`compute_stage_layer_ranges`，即 `layer_to_logical_stage` 的 key 为 `0..num_layers-1`。
- **模型侧**：`state_migration/layer_mapping._dump_layer_mapping` 用 `len(container)` 得到本 rank 的 local 层数；`iter_layer_params_from_mapping` 产出 `global_layer_idx = local_idx + layer_offset`，隐含「全局层数 = 各 rank (local 数/offset) 一致」。
- 若 `args.num_layers` ≠ 实际总层数，会出现：planner 里 `layer_to_logical_stage.get(layer_id)` 为 `None`（layer_id 超出 0..num_layers-1），该层被 `continue` 跳过，对应参数不被迁移，新模型缺参数。

**缓解**：保证训练配置里 `num_layers` 与模型总层数一致；若有校验层数的逻辑，应在 FT 路径也跑。

### 3.2 planner 回退 path 的 layer_offset

- `planner.build_plan` 中：`iterator = layer_param_iter if layer_param_iter is not None else iter_layer_params(model_for_params)`。
- 容错路径中 hotswap 始终传入 `layer_param_iter`（且带显式 `layer_offset`），故当前不会走回退。
- 若未来有路径在拓扑已切换后调用 `prepare_fault_recovery_plan(..., layer_param_iter=None)`，回退会调用 `iter_layer_params_from_mapping(model)`，内部用 `_get_layer_offset_from_model(model)`，可能读到已更新的 `parallel_state`，得到的是新拓扑的 offset，与 old_ownership 基于的旧拓扑不一致，导致 layer_id↔stage 错配。

**缓解**：在需要与「旧拓扑」一致的场景（如 FT repair），禁止不传 `layer_param_iter`；或在 doc/assert 中明确「拓扑切换后必须显式传 layer_param_iter」。

---

## 4. 无冲突部分

- **命名与状态**：`state_migration.layer_mapping` 与 `dynamic_topology.planning.layer_mapping` 无共享全局变量、无相同导出符号，不会互相覆盖。
- **数据流**：两者产出语义不同（模型 param↔layer vs 拓扑 stage↔layer range），在「全局 layer index 一致」的前提下是互补的；冲突只来自「谁定义 layer 边界」和「num_layers / layer_offset 是否一致」。

---

## 5. 建议改动清单

1. **必须**：在 `_build_old_snapshot_metadata` 中，用 `compute_stage_layer_ranges(num_layers, depth)` 生成每个 pipeline 的 `stage_layer_ranges`，替换当前 ceil 公式，使与 planning/topology 一致。（已做）
2. **必须**：在 `build_layer_ownership` 的异构分支中，不再信任 `snapshot.pipeline_replicas[].stages[].layer_range`，改为对每个 replica 调用 `compute_stage_layer_ranges(num_layers, len(replica.stages))` 作为 layer 范围的唯一来源，与同构路径一致。（已做）
3. **建议**：在 `prepare_fault_recovery_plan` 或 hotswap 的 doc 中写明：拓扑切换后必须传入 `layer_param_iter`（含正确 `layer_offset`），不得依赖 `_get_layer_offset_from_model`。
4. **可选**：在 `build_plan` 中若 `layer_param_iter is None` 且检测到存在「旧/新 topology 已切换」的上下文，打 warning 或 raise，避免静默使用错误 offset。

---

## 6. 为何同构才调 compute_stage_layer_ranges？是否设计缺陷？

- **原因**：原先同构路径在 `build_layer_ownership` 内直接调 `compute_stage_layer_ranges`；异构路径则直接使用 `snapshot.pipeline_replicas[].stages[].layer_range`，即「信任 snapshot 的建造方」。
- **是设计缺陷**：layer 边界存在两套来源（同构=拓扑内计算，异构=信任 snapshot），若 snapshot 用不同公式或外部写入错误 `layer_range`，会与 old_ownership 不一致，且难以排查。
- **修复**：异构分支改为在 `build_layer_ownership` 内按每个 replica 的 `pp_size` 调用 `compute_stage_layer_ranges(num_layers, pp_size)` 得到范围，不再使用 `stage.layer_range` 作为 ownership 的 layer 边界；snapshot 中的 `layer_range` 仍可供 P2P/通信等其它逻辑使用，但 layer ownership 与迁移规划以 topology 内计算为准。

---

## 7. 异构使用限制审核（全仓库）

### 7.1 公式一致性

- **compute_stage_layer_ranges**（planning/layer_mapping.py）：前 (pp_size-1) 个 stage 各 `num_layers // pp_size`，最后一 stage 取剩余；与 Megatron 模型/rebuild 一致。（已统一为「余数摊到最后一 stage」）
- **compute_layer_distribution**（heterogeneous_pipeline.py）：逻辑与上相同，仅返回类型为 `List[Tuple]`。

### 7.2 设置 pipeline_replicas / layer_range 的调用链

| 位置 | 用途 | layer 范围来源 |
|------|------|----------------|
| trainer_wrapper._build_full_topology_snapshot_for_migration | FT 容错：构建 next_snapshot | `compute_layer_distribution(num_layers, pp_size)` 每 replica |
| heterogeneous_pipeline.create_heterogeneous_route_plan | 通用异构 route plan | `compute_layer_distribution(total_layers, pp_size)` |
| control_plane 反序列化 | 从广播数据重建 HeterogeneousRoutePlan | 信任 wire 上的 `layer_range`（通常来自上述两处） |

### 7.3 使用 snapshot.pipeline_replicas / layer_range 的消费者

| 位置 | 用途 | 修复后是否仍依赖 snapshot.layer_range |
|------|------|----------------------------------------|
| topology.build_layer_ownership | 构建 layer ownership | 否，已改为用 `compute_stage_layer_ranges` 计算 |
| rebuild.get_layer_offset_from_snapshot | 本 rank 的 layer offset | 是，仍读 `stage.layer_range[0]`（仅 offset，与 ownership 边界一致即可） |
| heterogeneous_builder / heterogeneous_ddp / grad_sync | P2P、DDP、梯度 sync | 是，仍用 snapshot 的 `layer_range` 做通信与 bucket 划分 |

### 7.4 限制与建议

- **限制**：control_plane 反序列化得到的 `layer_range` 若与 `compute_stage_layer_ranges` 不一致（例如外部构造或旧版本序列化），rebuild/heterogeneous_ddp/grad_sync 仍会按 snapshot 的 `layer_range` 运行；仅 **layer ownership 与迁移规划** 已统一为 topology 内计算，不再依赖该值。
- **建议**：若需强一致，可在 snapshot 建造方（如 create_heterogeneous_route_plan、_build_full_topology_snapshot_for_migration）中显式用 `compute_stage_layer_ranges` 的结果写回 `stage.layer_range`，或保留当前用 `compute_layer_distribution`（算法已一致），并在 doc 中约定「异构 snapshot 的 layer_range 必须由 compute_layer_distribution 或 compute_stage_layer_ranges 生成」。

---

## 8. “余数摊到前若干 stage”是否在所有情况下都执行？——否

### 8.1 使用「余数摊到最后一 stage」的路径（已统一）

- `planning/layer_mapping.compute_stage_layer_ranges`（已改为余数在最后）
- `heterogeneous_pipeline.compute_layer_distribution`（已改为余数在最后）
- `state_migration/topology.build_layer_ownership`（同构与异构均调用上述函数）
- `state_migration/topology.build_layer_ownership_from_stage_mapping`（在未传 `stage_layer_ranges` 时）
- `trainer_wrapper._build_old_snapshot_metadata`（旧拓扑 metadata）
- `state_migration/rebuild.get_layer_offset_for_runtime`、`_get_current_layer_offset`
- `state_migration/layer_mapping._get_layer_offset_from_model` fallback
- `transformer_layer.get_transformer_layer_offset` 默认

### 8.2 模型侧

- `transformer_block.get_num_layers_to_build` 默认路径**要求** `num_layers % pipeline_model_parallel_size == 0`。
- `transformer_layer.get_transformer_layer_offset` 默认：`offset = pp_rank * (num_layers // pp_size)`，与上述统一公式一致。

### 8.3 结论

- 已统一为「前 (pp_size-1) 个 stage 各 num_layers // pp_size，最后一 stage 取剩余」，与 Megatron 模型/rebuild 一致；当 `num_layers % pp_size == 0` 时行为不变。

---

## 9. 模型侧是否为 Megatron 默认逻辑？改动难度？

### 9.1 是的，属于 Megatron 默认逻辑

- **transformer_block 默认路径**（无 custom layout、无 `num_layers_in_first/last_pipeline_stage`）显式要求：
  - `num_layers % pipeline_model_parallel_size == 0`（见 155–157 行），即**默认不允许有余数**。
- 在该默认下，每 stage 层数为 `num_layers // pp_size`，offset 为 `pp_rank * (num_layers // pp_size)`，等价于「均匀划分」；若强行在有余数时套用同一公式，则等价于「余数在最后一 stage」。
- 因此：**默认 Megatron 行为 = 要求整除 + 均匀划分**；在「不整除」情形下，模型当前实现语义等价于「余数在最后」，与 rebuild/layer_mapping 的 fallback 一致。

### 9.2 改模型侧的难度较大

若在**模型侧**改为「余数摊到前若干 stage」：

- 需改动：`transformer_block.get_num_layers_to_build`（放宽或取消 assert、按「余数在前」重算每 stage 层数）、`transformer_layer.get_transformer_layer_offset`（按新划分算 offset）、可能还有 `transformer_config` / `pipeline_parallel_layer_layout` 等。
- 影响面：所有依赖「每 stage 层数 = num_layers // pp_size」的逻辑（如 fp8 的 max_bf16_layers_per_pipeline_stage、virtual pipeline 等）都需检查；且当 `num_layers % pp_size != 0` 时，各 rank 的 layer 范围会变，**已有 checkpoint/脚本若假设整除或当前划分会不兼容**。
- 结论：**改动模型侧成本高、影响范围大**，不推荐仅为与 migration 一致而改模型。

### 9.3 已采用：迁移侧统一为「余数摊到最后一 stage」

- 已将 `compute_stage_layer_ranges` 与 `compute_layer_distribution` 改为「前 (pp_size - 1) 个 stage 各 `num_layers // pp_size`，最后一 stage 取剩余」，与模型及 rebuild/layer_mapping 一致。
- 调用方（topology、trainer_wrapper、heterogeneous_pipeline）无需改接口；默认整除场景下行为不变。

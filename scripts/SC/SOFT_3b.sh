#!/bin/bash
#SBATCH -J SOFT_3b_60   # 作业名：容错测试
#SBATCH -p gpu                        # 分区名称
#SBATCH -N 8                          # 节点数（2 节点）
#SBATCH --ntasks-per-node=4           # 每节点 4 任务（4 GPU）
#SBATCH --gpus-per-node=4             # 每节点 4 GPU（共 8 GPU）
#SBATCH -t 4:15:00                    # 运行时间
#SBATCH -o /home/bingxing2/home/scx9kvs/lzx/Megatron-LM/scripts/logs/%x_%j.out
#SBATCH -e /home/bingxing2/home/scx9kvs/lzx/Megatron-LM/scripts/logs/%x_%j.err

# 项目根目录：sbatch 时作业 cwd 可能为 /var/spool/xxx，不能依赖 $(pwd)，故用显式默认或 REPO_ROOT
REPO_ROOT="${REPO_ROOT:-/home/bingxing2/home/scx9kvs/lzx/Megatron-LM}"
export REPO_ROOT
SCRIPT_DIR="${REPO_ROOT}/scripts"
LZX_ROOT="$(dirname "${REPO_ROOT}")"
mkdir -p "${REPO_ROOT}/scripts/logs"


# =============================================================================
# 环境设置（source env.sh 保持与项目环境一致）
# =============================================================================

source "${LZX_ROOT}/env.sh"

# CUDA/NCCL 设置（多节点需可用网卡，否则会报 "Bootstrap : no socket interface found"）
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# 多节点网络：若 bond0 存在则用 bond0+IB，否则用 TCP+首个非 lo 网卡（避免 no socket interface found）
if ip link show bond0 &>/dev/null || [ -d /sys/class/net/bond0 ]; then
    export NCCL_IB_DISABLE=0
    export NCCL_IB_HCA=mlx5_0:1,mlx5_1:1,mlx5_3:1,mlx5_4:1
    export NCCL_SOCKET_IFNAME=bond0
else
    export NCCL_IB_DISABLE=1
    for iface in eth0 eth1 bond0 ib0; do
        if ip link show "$iface" &>/dev/null 2>&1 || [ -d "/sys/class/net/$iface" ]; then
            export NCCL_SOCKET_IFNAME="$iface"
            break
        fi
    done
    # 若仍未设置且为单机测试，可用 lo（仅限单节点）
    if [ -z "${NCCL_SOCKET_IFNAME}" ]; then
        export NCCL_SOCKET_IFNAME=lo
    fi
fi

# =============================================================================
# 配置参数
# =============================================================================

# 路径（本地词表，不联网；需确保 vocab.json / merges.txt 已存在）
MEGATRON_ROOT="${REPO_ROOT}"
DATA_PATH="${LZX_ROOT}/data/megatron/processed_codeparrot_content_document"
VOCAB_FILE="${LZX_ROOT}/data/megatron/vocab.json"
MERGE_FILE="${LZX_ROOT}/data/megatron/merges.txt"
SPLIT="90,5,5"

# 拓扑配置（2 节点 × 4 GPU = 8）
WORLD_SIZE=32              # 总 GPU 数
TP_SIZE=1                 # 张量并行度
PP_SIZE=8                 # 流水线并行度
DP_SIZE=4                 # 数据并行度

# 故障注入配置（支持多次注入）
# 注意：rank 为初始 rank（SLURM_PROCID/作业启动时的 rank），不是重映射后的当前逻辑 rank
FAILURE_RANK=31            # 第一次注入故障的 rank（初始 rank）
FAILURE_DELAY=300          # 第一次注入延迟（秒）
FAILURE_RANK_2=30         # 第二次注入的 rank（初始 rank；置空或注释则只注入一次）
FAILURE_DELAY_2=3900        # 第二次注入延迟（秒，从作业开始；120+120=240 即第一次后 120s 再注入）
FAILURE_RANK_3=29          # 第三次注入的 rank（置空或注释则只注入一次）
FAILURE_DELAY_3=7500        # 第三次注入延迟（秒，从作业开始；120+120+120=360 即第一次后 120s 再注入）
FAILURE_RANK_4=28          # 第四次注入的 rank（置空或注释则只注入一次）
FAILURE_DELAY_4=11100        # 第四次注入延迟（秒，从作业开始；120+120+120+120=480 即第一次后 120s 再注入）

# 模型配置（小模型用于测试）
NUM_LAYERS=32              # 8层
HIDDEN_SIZE=2560
NUM_ATTENTION_HEADS=32
SEQ_LENGTH=1024
MAX_POS_EMB=4096

# 训练配置
MICRO_BATCH_SIZE=1
GLOBAL_BATCH_SIZE=512
# total_microbatches for FT reconfig: sum of microbatches across all pipelines = global_batch_size / micro_batch_size
NUM_MICROBATCHES=$((GLOBAL_BATCH_SIZE / MICRO_BATCH_SIZE))
LR=0.0001
MIN_LR=1e-6
TRAIN_ITERS=320000           # 总训练步数（足够长以观察故障恢复）

# 禁用Checkpoint/Validation
SAVE_INTERVAL=999999
EVAL_INTERVAL=999999
EVAL_ITERS=0

# Manager/Agent 配置
HEARTBEAT_INTERVAL=15.0   # Agent 心跳间隔（秒）
HEARTBEAT_TIMEOUT=30.0    # Manager 心跳超时（秒）
MANAGER_PORT=29600        # Manager 端口
MASTER_PORT=29501         # PyTorch 分布式训练端口

# =============================================================================
# 打印配置信息
# =============================================================================

cd "${MEGATRON_ROOT}" || exit 1

echo ""
echo "=============================================================="
echo "   容错测试 (2 节点 × 4 GPU = 8: PP=2, DP=4, 故障注入 rank ${FAILURE_RANK})"
echo "=============================================================="
echo ""
echo "初始拓扑:"
echo "  - 2 节点，每节点 4 GPU，共 ${WORLD_SIZE} 个 GPU"
echo "  - TP=${TP_SIZE}, PP=${PP_SIZE}, DP=${DP_SIZE}"
echo "  - Replica 0: ranks [0, 1], Replica 1: [2, 3], Replica 2: [4, 5], Replica 3: [6, 7]"
echo ""
echo "故障注入配置:"
SCHEDULE_LIST="${FAILURE_RANK}:${FAILURE_DELAY}"
n=1; echo "  - 第${n}次: rank ${FAILURE_RANK} @ ${FAILURE_DELAY}s"
for i in 2 3 4 5 6 7; do
    r="FAILURE_RANK_${i}"; d="FAILURE_DELAY_${i}"
    if [ -n "${!r:-}" ]; then
        n=$((n+1))
        SCHEDULE_LIST="${SCHEDULE_LIST},${!r}:${!d}"
        echo "  - 第${n}次: rank ${!r} @ ${!d}s"
    fi
done
echo "  - 故障类型: 控制文件触发 (Manager 协调)"
echo ""
echo "模型配置："
echo "  - 层数: ${NUM_LAYERS}"
echo "  - 隐藏层大小: ${HIDDEN_SIZE}"
echo "  - 注意力头数: ${NUM_ATTENTION_HEADS}"
echo "  - 序列长度: ${SEQ_LENGTH}"
echo ""
echo "训练配置："
echo "  - 总训练步数: ${TRAIN_ITERS}"
echo "  - Micro batch size: ${MICRO_BATCH_SIZE}"
echo "  - Global batch size: ${GLOBAL_BATCH_SIZE}"
echo "  - Num microbatches (FT): ${NUM_MICROBATCHES}"
echo ""
echo "容错配置："
echo "  - 心跳间隔: ${HEARTBEAT_INTERVAL} 秒"
echo "  - 心跳超时: ${HEARTBEAT_TIMEOUT} 秒"
echo "  - Manager 端口: ${MANAGER_PORT}"
echo ""
echo "=============================================================="
echo ""

# =============================================================================
# 构建训练脚本参数
# =============================================================================

TRAINER_ARGS="--num-layers ${NUM_LAYERS} \
    --hidden-size ${HIDDEN_SIZE} \
    --num-attention-heads ${NUM_ATTENTION_HEADS} \
    --transformer-impl local \
    --data-path ${DATA_PATH} \
    --split ${SPLIT} \
    --seq-length ${SEQ_LENGTH} \
    --max-position-embeddings ${MAX_POS_EMB} \
    --tokenizer-type GPT2BPETokenizer \
    --vocab-file ${VOCAB_FILE} \
    --merge-file ${MERGE_FILE} \
    --legacy-tokenizer \
    --untie-embeddings-and-output-weights \
    --normalization LayerNorm \
    --no-persist-layer-norm \
    --no-masked-softmax-fusion \
    --attention-softmax-in-fp32 \
    --recompute-granularity selective \
    --micro-batch-size ${MICRO_BATCH_SIZE} \
    --global-batch-size ${GLOBAL_BATCH_SIZE} \
    --lr ${LR} \
    --min-lr ${MIN_LR} \
    --lr-decay-style cosine \
    --weight-decay 0.01 \
    --clip-grad 0.0 \
    --lr-warmup-fraction 0.1 \
    --train-iters ${TRAIN_ITERS} \
    --save-interval ${SAVE_INTERVAL} \
    --eval-interval ${EVAL_INTERVAL} \
    --eval-iters ${EVAL_ITERS} \
    --log-interval 1 \
    --log-throughput \
    --timing-log-level 0 \
    --bf16 \
    --ft-skip-loss-all-reduce"

# =============================================================================
# 启动容错训练测试
# =============================================================================

# 多节点：rank 0 所在节点为 manager/master
MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames ${SLURM_JOB_NODELIST:-localhost} 2>/dev/null | head -1)}"
export MASTER_ADDR
export MASTER_PORT=${MASTER_PORT}

echo ">>> 启动容错训练测试 (srun 多节点)..."
echo ">>> MASTER_ADDR=${MASTER_ADDR}"
INJECT_ARGS="--inject-failure-schedule ${SCHEDULE_LIST}"
echo ">>> 故障注入时序: ${SCHEDULE_LIST}"
echo ""

# 容错测试时 rank 会被注入故障退出，不可用 kill-on-bad-exit=1 否则 srun 会终止整个 step
srun --kill-on-bad-exit=0 python "${MEGATRON_ROOT}/scripts/launch_mat_training.py" \
    --role srun \
    --world-size ${WORLD_SIZE} \
    --tp-size ${TP_SIZE} \
    --pp-size ${PP_SIZE} \
    --dp-size ${DP_SIZE} \
    --num-microbatches ${NUM_MICROBATCHES} \
    --manager-addr "${MASTER_ADDR}" \
    --master-addr "${MASTER_ADDR}" \
    --manager-port ${MANAGER_PORT} \
    --master-port ${MASTER_PORT} \
    --trainer-script pretrain_gpt_fault_tolerance.py \
    --trainer-args "${TRAINER_ARGS}" \
    --heartbeat-interval ${HEARTBEAT_INTERVAL} \
    --heartbeat-timeout ${HEARTBEAT_TIMEOUT} \
    ${INJECT_ARGS} \
    --log-level INFO

EXIT_CODE=$?



#!/bin/bash
#SBATCH -J MCP_1b_30   # 作业名：容错测试
#SBATCH -p gpu                        # 分区名称
#SBATCH -N 3                          # 节点数（2 节点）
#SBATCH --ntasks-per-node=4           # 每节点 4 任务（每任务 1 GPU，共 32 GPU）
#SBATCH --gpus-per-node=4             # 每节点 4 GPU
#SBATCH -t 2:05:00                    # 总时间 ≥ 各次运行时间之和
#SBATCH -o /home/bingxing2/home/scx9kvs/lzx/Megatron-LM/scripts/logs/%x_%j.out
#SBATCH -e /home/bingxing2/home/scx9kvs/lzx/Megatron-LM/scripts/logs/%x_%j.err


# 项目根目录：sbatch 时作业 cwd 可能为 /var/spool/xxx，不能依赖 $(pwd)，故用显式默认或 REPO_ROOT
REPO_ROOT="${REPO_ROOT:-/home/bingxing2/home/scx9kvs/lzx/Megatron-LM}"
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


GPUS_PER_NODE=4
# Change for multinode config
MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames ${SLURM_JOB_NODELIST:-localhost} 2>/dev/null | head -1)}"
MASTER_PORT=29500
NUM_NODES=3
WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

# 多节点：rank 0 所在节点为 manager/master
MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames ${SLURM_JOB_NODELIST:-localhost} 2>/dev/null | head -1)}"
export MASTER_ADDR
export MASTER_PORT=${MASTER_PORT}

CHECKPOINT_PATH="${LZX_ROOT}/checkpoint/MCP/1b"
TENSORBOARD_LOGS_PATH="${LZX_ROOT}/logs"
VOCAB_FILE="${LZX_ROOT}/data/megatron/vocab.json"
MERGE_FILE="${LZX_ROOT}/data/megatron/merges.txt"
DATA_PATH="${LZX_ROOT}/data/megatron/processed_codeparrot_content_document"

# 多节点：srun 每 GPU 起 1 个进程，共 32 进程；Megatron 从环境变量读 RANK/WORLD_SIZE/LOCAL_RANK，无需 torchrun
export WORLD_SIZE=$(($GPUS_PER_NODE*$NUM_NODES))

GPT_MODEL_ARGS=(
    --use-mcore-models
    --num-layers 24
    --hidden-size 2048
    --num-attention-heads 16
    --seq-length 1024
    --max-position-embeddings 2048
    --transformer-impl local
    --tokenizer-type GPT2BPETokenizer
    --legacy-tokenizer
    --untie-embeddings-and-output-weights
    --normalization LayerNorm
    --no-persist-layer-norm
    --position-embedding-type none
    --no-masked-softmax-fusion
    --attention-softmax-in-fp32
    --recompute-granularity selective
)

TRAINING_ARGS=(
    --micro-batch-size 1
    --global-batch-size 512
    --train-iters 500000
    --weight-decay 0.01
    --adam-beta1 0.9
    --adam-beta2 0.95
    --init-method-std 0.006
    --clip-grad 0.0
    --bf16
    --lr 6.0e-5
    --lr-decay-style cosine
    --min-lr 6.0e-6
    --lr-warmup-fraction 0.1
    --lr-decay-iters 430000
)

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size 1 
	--pipeline-model-parallel-size 3 
)

DATA_ARGS=(
    --data-path $DATA_PATH
    --vocab-file $VOCAB_FILE
    --merge-file $MERGE_FILE
    --split 90,5,5
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --save-interval 10 
    --eval-interval 999999 
    --save $CHECKPOINT_PATH 
    --load $CHECKPOINT_PATH 
    --eval-iters 0
    --tensorboard-dir $TENSORBOARD_LOGS_PATH 
)

# 每次运行的最大时间（秒），按需修改，如 "300 600 900" 表示 5min、10min、15min
RUN_TIMES="${RUN_TIMES:-1800 1800 1800 1800}"
cd "${REPO_ROOT}" || exit 1

for i in ${RUN_TIMES}; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Run (timeout ${i}s)"
    timeout "$i" srun -N $NUM_NODES --ntasks=$WORLD_SIZE --ntasks-per-node=$GPUS_PER_NODE -- \
        bash -c 'export CUDA_VISIBLE_DEVICES=$((SLURM_PROCID % 4)); export RANK=$SLURM_PROCID LOCAL_RANK=0 WORLD_SIZE='"$WORLD_SIZE"'; exec python pretrain_gpt.py "$@"' _ \
        "${GPT_MODEL_ARGS[@]}" "${TRAINING_ARGS[@]}" "${MODEL_PARALLEL_ARGS[@]}" "${DATA_ARGS[@]}" "${EVAL_AND_LOGGING_ARGS[@]}" || true
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] End run (timeout ${i}s, exit $?)"
done
echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] All runs finished."
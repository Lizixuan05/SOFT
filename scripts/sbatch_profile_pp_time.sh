#!/bin/bash
#SBATCH -J profile_pp_time      # 作业名：PP 时间 profiling（单次）
#SBATCH -p gpu
#SBATCH -N 8                    # 默认 2 节点 × 4 GPU；若只跑 PP 个进程，提交时用 -N/--ntasks 覆盖
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH -t 2:00:00
#SBATCH -o /home/bingxing2/home/scx9kvs/lzx/Megatron-LM/scripts/logs/%x_%j.out
#SBATCH -e /home/bingxing2/home/scx9kvs/lzx/Megatron-LM/scripts/logs/%x_%j.err

# =============================================================================
# 单次 PP 时间 Profiling：只运行一个指定 pipeline-model-parallel-size
#
# 使用方式（示例）：
#   sbatch --export=PP=4 sbatch_profile_pp_time.sh
# 或在脚本外先 export PP=4 再 sbatch。
#
# 只启动 PP 个进程：srun -n "${PP}" 已限制为 PP 个 rank，多申请的卡会空闲。
# 若希望只申请 PP 张卡（不浪费配额），提交时覆盖资源，例如 PP=4 时：
#   sbatch --export=PP=4 -N 1 --ntasks-per-node=4 --gpus-per-node=4 sbatch_profile_pp_time.sh
#
# 结果：
#   - 训练日志：profile_pipeline_results/log_pp${PP}.txt
#   - 平均步时间：profile_pipeline_results/profile_pp${PP}.json
# =============================================================================

set -e

# ------------------------- 基本配置 -------------------------
REPO_ROOT="${REPO_ROOT:-/home/bingxing2/home/scx9kvs/lzx/Megatron-LM}"
LZX_ROOT="$(dirname "${REPO_ROOT}")"
MEGATRON_ROOT="${REPO_ROOT}"
mkdir -p "${REPO_ROOT}/scripts/logs"

# 必须指定 PP，默认给 1 以防漏设；建议用 sbatch --export=PP=... 显式指定
PP="${PP:-8}"
if ! [[ "$PP" =~ ^[0-9]+$ ]] || [ "$PP" -le 0 ]; then
  echo "[ERROR] PP 环境变量无效：'$PP'，请用 sbatch --export=PP=4 ... 形式指定正整数。" >&2
  exit 1
fi

PROFILE_RESULTS_DIR="${PROFILE_RESULTS_DIR:-$MEGATRON_ROOT/profile_pipeline_results}"
mkdir -p "$PROFILE_RESULTS_DIR"

# ------------------------- 环境与 NCCL -------------------------
source "${LZX_ROOT}/env.sh"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_DEBUG=WARN
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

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
    [ -z "${NCCL_SOCKET_IFNAME}" ] && export NCCL_SOCKET_IFNAME=lo
fi

# ------------------------- 模型与数据 -------------------------
DATA_PATH="${DATA_PATH:-${LZX_ROOT}/data/megatron/processed_codeparrot_content_document}"
VOCAB_FILE="${VOCAB_FILE:-${LZX_ROOT}/data/megatron/vocab.json}"
MERGE_FILE="${MERGE_FILE:-${LZX_ROOT}/data/megatron/merges.txt}"
SPLIT="90,5,5"

NUM_LAYERS="${NUM_LAYERS:-32}"
HIDDEN_SIZE="${HIDDEN_SIZE:-4096}"
NUM_ATTENTION_HEADS="${NUM_ATTENTION_HEADS:-32}"
SEQ_LENGTH="${SEQ_LENGTH:-1024}"
MAX_POS_EMB="${MAX_POS_EMB:-4096}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-512}"
PROFILE_ITERS="${PROFILE_ITERS:-10}"
LOG_INTERVAL=1
MASTER_PORT="${MASTER_PORT:-29502}"

cd "${MEGATRON_ROOT}" || exit 1

MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostnames "${SLURM_JOB_NODELIST:-localhost}" 2>/dev/null | head -1)}"
export MASTER_ADDR
export MASTER_PORT

logfile="${PROFILE_RESULTS_DIR}/log_pp${PP}.txt"
jsonfile="${PROFILE_RESULTS_DIR}/profile_pp${PP}.json"

echo "=============================================================="
echo "  单次 PP Profiling: PP=${PP}, iters=${PROFILE_ITERS}"
echo "  RESULTS_DIR=${PROFILE_RESULTS_DIR}"
echo "  模型: layers=${NUM_LAYERS} hidden=${HIDDEN_SIZE} heads=${NUM_ATTENTION_HEADS} seq=${SEQ_LENGTH}"
echo "=============================================================="

extract_iter_ms() {
  grep -oE 'elapsed time per iteration \(ms\): [0-9.]+' "$1" 2>/dev/null | grep -oE '[0-9.]+$' || true
}

COMMON_ARGS="--num-layers ${NUM_LAYERS} --hidden-size ${HIDDEN_SIZE} --num-attention-heads ${NUM_ATTENTION_HEADS} \
  --transformer-impl local --seq-length ${SEQ_LENGTH} --max-position-embeddings ${MAX_POS_EMB} \
  --tokenizer-type GPT2BPETokenizer --vocab-file ${VOCAB_FILE} --merge-file ${MERGE_FILE} --legacy-tokenizer \
  --data-path ${DATA_PATH} --split ${SPLIT} \
  --untie-embeddings-and-output-weights --normalization LayerNorm --no-persist-layer-norm \
  --no-masked-softmax-fusion --attention-softmax-in-fp32 --recompute-granularity selective \
  --micro-batch-size ${MICRO_BATCH_SIZE} --global-batch-size ${GLOBAL_BATCH_SIZE} \
  --train-iters ${PROFILE_ITERS} --log-interval ${LOG_INTERVAL} \
  --eval-interval 999999 --eval-iters 0 \
  --lr 1e-4 --min-lr 1e-6 --lr-decay-style cosine --weight-decay 0.01 --clip-grad 0.0 --lr-warmup-fraction 0.01 \
  --bf16"

# ------------------------- 启动单次 PP 训练 -------------------------
# srun -n ${PP}：只启动 PP 个进程（已申请 2 节点 8 卡时，PP=4 则只用 4 卡，其余空闲）
# 若希望只申请 PP 张卡，提交时覆盖资源，例如：sbatch --export=PP=4 -N 1 --ntasks-per-node=4 --gpus-per-node=4 sbatch_profile_pp_time.sh
set -x
srun --kill-on-bad-exit=1 -n "${PP}" bash -c "
  export RANK=\${SLURM_PROCID:-0}
  export LOCAL_RANK=\${SLURM_LOCALID:-0}
  export WORLD_SIZE=${PP}
  export MASTER_ADDR=${MASTER_ADDR}
  export MASTER_PORT=${MASTER_PORT}
  exec python ${MEGATRON_ROOT}/pretrain_gpt.py \
    --pipeline-model-parallel-size ${PP} \
    --tensor-model-parallel-size 1 \
    ${COMMON_ARGS}
" 2>&1 | tee "$logfile"
set +x

# ------------------------- 解析时间并写 JSON -------------------------
iter_ms=""
if [ -f "$logfile" ]; then
  vals=($(extract_iter_ms "$logfile"))
  if [ ${#vals[@]} -gt 0 ]; then
    sum=0
    for v in "${vals[@]}"; do
      sum=$(echo "$sum + $v" | bc 2>/dev/null || echo "$sum")
    done
    if [ ${#vals[@]} -gt 1 ]; then
      iter_ms=$(echo "scale=2; $sum / ${#vals[@]}" | bc 2>/dev/null)
    else
      iter_ms="${vals[0]}"
    fi
  fi
fi

if [ -z "$iter_ms" ]; then
  echo "WARN: 未解析到 'elapsed time per iteration'，未生成 profile_pp${PP}.json" >&2
  exit 1
fi

echo "{\"pp_size\": ${PP}, \"avg_iter_time_ms\": ${iter_ms}}" > "$jsonfile"
echo "    -> $jsonfile (avg_iter_time_ms=${iter_ms})"

echo "单次 PP=${PP} profiling 完成。"

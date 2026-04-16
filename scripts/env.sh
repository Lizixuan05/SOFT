# megatron_env环境变量
# 清理环境变量
unset LD_LIBRARY_PATH
# 加载cuda和cudnn
module unload compilers/cuda
module load compilers/cuda/12.4
module load cudnn/8.9.5.29_cuda12.x
# 初始化 conda 并激活环境
source $(conda info --base)/etc/profile.d/conda.sh
# conda activate tor240-cp310-cu124-env #更改
conda activate soft_env #更改
# 设置cudnn编译路径
# 与 module load cudnn/8.9.5.29_cuda12.x 一致（/data/apps/ 在本机不存在）
export CUDNN_PATH=/home/bingxing2/apps/cudnn/8.9.5.29_cuda12.x
export CFLAGS="-I${CUDNN_PATH}/include $CFLAGS"
export CPATH="${CUDNN_PATH}/include:$CPATH"

# 设置基础LD_LIBRARY_PATH
# 需要添加cudnn、cuda、torch的库路径
# 需包含 CUPTI（libcupti.so.12）供 PyTorch 使用
export LD_LIBRARY_PATH=${CUDNN_PATH}/lib64:/home/bingxing2/apps/compilers/cuda/cuda-12.4/lib64:/home/bingxing2/apps/compilers/cuda/cuda-12.4/extras/CUPTI/lib64:$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib #更改
# 设置PYTHONPATH
export PYTHONPATH="/home/bingxing2/home/scx9kvs/lzx/Megatron-LM:$PYTHONPATH"

echo $LD_LIBRARY_PATH
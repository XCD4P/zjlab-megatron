#!/bin/bash
set -eo pipefail

ipcs -m | awk '$4 == 666 {print $2}' | while read shmid; do
    ipcrm -m $shmid
    echo "Deleted shared memory segment with ID: $shmid"
done
  
pip show flask >/dev/null 2>&1 || pip install flask -i https://pypi.org/simple --trusted-host pypi.org && pip install flask-restful -i https://pypi.org/simple --trusted-host pypi.org

START_TIME=$SECONDS

export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# export NVTE_DISABLE_FUSED_ATTENTION=1

# export PYTORCH_ENABLE_SAME_RANK_A100=1
# export NCCL_ALGO=Ring
# export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
# export ENABLE_BLAS_DETERMINISTIC_MODE=1


#-------------------------------------------------------------------
#Setting the environment variables
export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=${MACA_PATH}/mxgpu_llvm/bin
export MACA_CLANG=${MACA_PATH}/mxgpu_llvm
export DEVINFO_ROOT=${MACA_PATH}
export CUCC_PATH=${MACA_PATH}/tools/cu-bridge
export CUDA_PATH=${CUCC_PATH}
export PATH=${CUCC_PATH}:${MACA_PATH}/bin:${MACA_CLANG}/bin:${PATH}
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/ompi/lib:${MACA_PATH}/mxgpu_llvm/lib:$LD_LIBRARY_PATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MACA_SMALL_PAGESIZE_ENABLE=1
export SET_DEVICE_NUMA_PREFERRED=1
export MAX_JOBS=20
export PYTORCH_ENABLE_SAME_RAND_A100=1
export NVTE_FLASH_ATTN=1
export NVTE_FUSED_ATTN=0
# export MCCL_SOCKET_IFNAME=ens20f0np0
# export GLOO_SOCKET_IFNAME=ens20f0np0
#
# solve no nccl timeout in compiling fused kernels wait
export TORCH_NCCL_ASYNC_ERROR_HANDLING=3
export MCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export MCCL_IB_HCA=mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5
# export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MACA_DIRECT_DISPATCH=1


MEGATRON_PATH=/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/workspace/metax-megatron-0.12
export PYTHONPATH=${MEGATRON_PATH}/:${PYTHONPATH}
export CUDA_DEVICE_MAX_CONNECTIONS=1

export CUDA_VISIBLE_DEVICES="0"
GPUS_PER_NODE=`echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}'`
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
NODE_RANK=${RANK:-0}
NNODES=${WORLD_SIZE:-1}
GPUS_PER_NODE=${TQ_GPU_NUM:-8}
MASTER_PORT=${MASTER_PORT:-9988}

# DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE --nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port $MASTER_PORT"
DISTRIBUTED_ARGS="--nproc_per_node 1 --nnodes 1 --node_rank 0 --master_addr $MASTER_ADDR --master_port $MASTER_PORT"


# model_path="/mnt/dataset-12.8t/public/tz/checkpoint/021-moe-32B-pretrain-5w"
# model_path="/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/output/qwen3-1B/checkpoint/Qwen3-1B-Dense--tp-1-pp-1-ep-1-gbs-2048/"
model_path="/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/output/qwen3-1B/checkpoint/Qwen3--tp-1-pp-1-ep-1-gbs-4096/"

# --transformer-impl transformer_engine 
torchrun $DISTRIBUTED_ARGS \
            ./simple.py \
            --load $model_path \
            --tensor-model-parallel-size 1 \
            --pipeline-model-parallel-size 1 \
            --qk-layernorm --tokenizer-model /mnt/gxnbdrw-2/gxnbdrw-2/model/Qwen3-30B-A3B --max-position-embeddings 4096 --num-layers 18 --hidden-size 2048 --ffn-hidden-size 6144 --num-attention-heads 8 --kv-channels 128 --tokenizer-type HuggingFaceTokenizer --rotary-base 1000000 --untie-embeddings-and-output-weights --disable-bias-linear --position-embedding-type rope --normalization RMSNorm --swiglu --attention-softmax-in-fp32 --group-query-attention --num-query-groups 8 --norm-epsilon 1e-6 --vocab-size 151936 --attention-backend flash --split 100,0,0 --log-interval 1 --tensorboard-dir /mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/output/qwen3-1B/tf_logs/Qwen3--tp-1-pp-1-ep-1-gbs-2048_2025.10.26-10.45 --tensorboard-queue-size 1 --log-timers-to-tensorboard --log-validation-ppl-to-tensorboard --save-interval 500 --eval-interval 13742 --eval-iters 0 --no-load-optim --no-load-rng --use-flash-attn --use-rotary-position-embeddings --use-flash-fusion --no-masked-softmax-fusion --use-distributed-optimizer --use-sdma-grad-comm --micro-batch-size 1 --lr 1e-4 --min-lr 1e-5 --lr-decay-style cosine --weight-decay 1e-1 --lr-warmup-fraction 0.01 --attention-dropout 0.0 --init-method-std 0.01 --hidden-dropout 0.0 --clip-grad 1.0 --adam-beta1 0.9 --adam-beta2 0.95 --initial-loss-scale 4096 --bf16 --train-iters 13742 --seq-length 4096 --exit-interval 13742 --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 --expert-model-parallel-size 1 --sequence-parallel --data-cache-path /mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/output/qwen3-1B/qwen3-a3b/data_cache --auto-detect-ckpt-format --ckpt-format torch_dist

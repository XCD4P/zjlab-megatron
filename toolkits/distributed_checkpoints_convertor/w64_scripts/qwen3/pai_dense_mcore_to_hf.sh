
#!/bin/bash
set -e
export MACA_PATH=/opt/maca
export MACA_SMALL_PAGESIZE_F=1
export PYTORCH_ENABLE_SAME_RANK_A100=1
export CUCC_PATH=${MACA_PATH}/tools/cu-bridge
export CUDA_PATH=${CUCC_PATH}
export PATH=${CUDA_PATH}:${PATH}
export PATH=${CUCC_PATH}:${MACA_PATH}/bin:${MACA_CLANG}/bin:${PATH}
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${LD_LIBRARY_PATH}
export PATH=/opt/conda/bin:/opt/maca/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:${PATH}

CURRENT_DIR="$( cd "$( dirname "$0" )" && pwd )"

CURRENT_DIR="$( cd "$( dirname "$0" )" && pwd )"
# ../../../../
ROOT_DIR=$( dirname $( dirname $( dirname $( dirname ${CURRENT_DIR}))))

CONVERTOR_DIR=$ROOT_DIR/toolkits/distributed_checkpoints_convertor/w64_scripts/impl
MEGATRON_PATH=$ROOT_DIR/Megatron-LM/W64/Megatron-LM-0.12.2-release
MEGATRON_PATCH_PATH=$ROOT_DIR/megatron_patch/w64_megatron_patch_0.12.2

export PYTHONPATH=${MEGATRON_PATCH_PATH}:${MEGATRON_PATH}:${CONVERTOR_DIR}:$PYTHONPATH
export CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true # for PyTorch >= 2.6



NUM_NODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
GPUS_PER_NODE=${KUBERNETES_CONTAINER_RESOURCE_GPU:-8}
MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-6000}


MODEL_SIZE=${MODEL_SIZE:-1B}
LOAD_DIR=${LOAD_DIR:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/output/qwen3-1B-FalconWika/checkpoint/Qwen3-1B-Pai-tp-1-pp-1-ep-1-gbs-2048-layers-18}
SAVE_DIR=${SAVE_DIR:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/output/qwen3-1B-FalconWika/converted/last}
MG2HF=true
USE_CUDA=true
PR=bf16
HF_DIR=${HF_DIR:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/workspace/Pai-Megatron-Patch/toolkits/distributed_checkpoints_convertor/Qwen3-1B}

OTHER_ARGS=()
if [ ${MG2HF} = true ]; then
    OTHER_ARGS+=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model ${HF_DIR}
        --hf-dir ${HF_DIR}
        --mcore2hf
    )
    mkdir -p ${SAVE_DIR}
    find -L ${HF_DIR} -maxdepth 1 -type f -name "*.json" -print0 | xargs -0 cp -t ${SAVE_DIR}
    find -L ${HF_DIR} -maxdepth 1 -type f -name "merges.txt" -print0 | xargs -0 cp -t ${SAVE_DIR}
else
    OTHER_ARGS+=(
        --tokenizer-type HuggingFaceTokenizer
        --tokenizer-model ${LOAD_DIR}
    )
    mkdir -p ${SAVE_DIR}
    find -L ${LOAD_DIR} -maxdepth 1 -type f -name "*.json" -print0 | xargs -0 cp -t ${SAVE_DIR}
    find -L ${LOAD_DIR} -maxdepth 1 -type f -name "merges.txt" -print0 | xargs -0 cp -t ${SAVE_DIR}
fi

if [ ${USE_CUDA} = true ]; then
    OTHER_ARGS+=(
        --use-gpu
    )
fi

if [ ${PR} = fp16 ]; then
    OTHER_ARGS+=(
        --fp16
    )
elif [ ${PR} = bf16 ]; then
    OTHER_ARGS+=(
        --bf16
    )
fi

if [ -z ${NUM_NODES} ]; then
    echo "Please Provide WORLD_SIZE"
    exit
fi

if [ -z ${NODE_RANK} ]; then
    echo "Please Provide RANK"
    exit
fi

if [ -z ${MASTER_ADDR} ]; then
    echo "Please Provide MASTER_ADDR"
    exit
fi

if [ -z ${MASTER_PORT} ]; then
    echo "Please Provide MASTER_PORT"
    exit
fi

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
)

GPT_MODEL_ARGS=(
    --normalization RMSNorm
    --swiglu
    --disable-bias-linear
    --seq-length 1
    --max-position-embeddings 4096
    --attention-backend flash # Can use (flash/fused/unfused/local)
    --position-embedding-type rope
    --kv-channels 128
    --qk-layernorm
    --group-query-attention
)

if [ $MODEL_SIZE = 0.6B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 28
        --hidden-size 1024
        --ffn-hidden-size 3072
        --num-attention-heads 16
        --num-query-groups 8
    )
    if [ -z  "$MODEL_PARALLEL_ARGS" ]; then
        MODEL_PARALLEL_ARGS=(
            --tensor-model-parallel-size 1
            --pipeline-model-parallel-size 4
        )
    fi
elif [ $MODEL_SIZE = 1B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 18
        --hidden-size 2048
        --ffn-hidden-size 6144
        --num-attention-heads 16
        --num-query-groups 8
    )
    if [ -z  "$MODEL_PARALLEL_ARGS" ]; then
        MODEL_PARALLEL_ARGS=(
            --tensor-model-parallel-size 1
            --pipeline-model-parallel-size 1
        )
    fi
elif [ $MODEL_SIZE = 4B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 36
        --hidden-size 2560
        --ffn-hidden-size 9728
        --num-attention-heads 32
        --num-query-groups 8
    )
    if [ -z  "$MODEL_PARALLEL_ARGS" ]; then
        MODEL_PARALLEL_ARGS=(
            --tensor-model-parallel-size 1
            --pipeline-model-parallel-size 4
        )
    fi
elif [ $MODEL_SIZE = 8B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 36
        --hidden-size 4096
        --ffn-hidden-size 12288
        --num-attention-heads 32
        --untie-embeddings-and-output-weights
        --num-query-groups 8
    )
    if [ -z  "$MODEL_PARALLEL_ARGS" ]; then
        MODEL_PARALLEL_ARGS=(
            --tensor-model-parallel-size 1
            --pipeline-model-parallel-size 4
        )
    fi
elif [ $MODEL_SIZE = 14B ]; then 
    GPT_MODEL_ARGS+=(
        --num-layers 40
        --hidden-size 5120
        --ffn-hidden-size 17408
        --num-attention-heads 40
        --untie-embeddings-and-output-weights
        --num-query-groups 8
    )
    if [ -z  "$MODEL_PARALLEL_ARGS" ]; then
        MODEL_PARALLEL_ARGS=(
            --tensor-model-parallel-size 1
            --pipeline-model-parallel-size 8
        )
    fi
elif [ $MODEL_SIZE = 32B ]; then
    GPT_MODEL_ARGS+=(
        --num-layers 64
        --hidden-size 5120
        --ffn-hidden-size 25600
        --num-attention-heads 64
        --untie-embeddings-and-output-weights
        --num-query-groups 8
    )
    if [ -z  "$MODEL_PARALLEL_ARGS" ]; then
        MODEL_PARALLEL_ARGS=(
            --tensor-model-parallel-size 1
            --pipeline-model-parallel-size 8
        )
    fi
fi

TRAINING_ARGS=(
    --micro-batch-size 1 
    --global-batch-size 1024
    --train-iters 500000 
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --init-method-std 0.006 
    --clip-grad 1.0 
    --bf16
    --lr 6.0e-5 
    --lr-decay-style cosine 
    --min-lr 6.0e-6
    --lr-warmup-fraction .001 
    --lr-decay-iters 430000 
)

EVAL_AND_LOGGING_ARGS=(
    --log-interval 100
    --save-interval 10000 
    --eval-interval 1000 
    --eval-iters 10
)

CONVERT_ARGS=(
    --model-type GPT 
    --load-dir ${LOAD_DIR}
    --save-dir ${SAVE_DIR}
    
    --padded-vocab-size 151936
    --no-load-optim
    --no-load-rng
    --logging-level 1
)

cmd="torchrun ${DISTRIBUTED_ARGS[@]} $CONVERTOR_DIR/convert.py \
    ${GPT_MODEL_ARGS[@]} \
    ${TRAINING_ARGS[@]} \
    ${MODEL_PARALLEL_ARGS[@]} \
    ${EVAL_AND_LOGGING_ARGS[@]} \
    ${CONVERT_ARGS[@]} \
    ${OTHER_ARGS[@]}"

echo $cmd
eval $cmd

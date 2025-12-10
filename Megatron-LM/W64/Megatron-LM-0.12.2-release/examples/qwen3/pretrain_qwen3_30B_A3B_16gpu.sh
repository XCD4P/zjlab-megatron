#!/bin/bash

export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=${MACA_PATH}/mxgpu_llvm/bin
export MACA_CLANG=${MACA_PATH}/mxgpu_llvm
export DEVINFO_ROOT=${MACA_PATH}
export CUCC_PATH=${MACA_PATH}/tools/cu-bridge
export CUDA_PATH=${CUCC_PATH}
export PATH=${CUCC_PATH}:${MACA_PATH}/bin:${MACA_CLANG}/bin:${PATH}
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${LD_LIBRARY_PATH}
export CUDA_DEVICE_MAX_CONNECTIONS=1
export MACA_SMALL_PAGESIZE_ENABLE=1
export SET_DEVICE_NUMA_PREFERRED=1
export MAX_JOBS=20
export PYTORCH_ENABLE_SAME_RAND_A100=1
export NVTE_FLASH_ATTN=1
export NVTE_FUSED_ATTN=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MACA_PROIRITY_QUEUE_POLICY=0xa11

GPUS_PER_NODE=8
MASTER_ADDR=ip_address
MASTER_PORT=6000
NNODES=2
NODE_RANK=$1
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

DATA_PATH="/sw_dragonfly/xxx/data/oscar_qwen3/oscar_10k_qwen3_text_document"
TOKENIZER_PATH="/pde_ai/models/llm/Qwen/Qwen3-30B-A3B/"

TP=1
PP=2
CP=1
EP=8
SEQ_LENGTH=4096
TRAIN_ITERS=100

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

MOE_ARGS="
    --num-experts 128 \
    --moe-router-topk 8 \
    --moe-router-load-balancing-type aux_loss \
    --moe-ffn-hidden-size 768 \
    --moe-grouped-gemm \
    --moe-grouped-gemm-local \
    --moe-permute-use-dense \
    --moe-permute-fusion \
    --moe-token-dispatcher-type alltoall \
    --moe-aux-loss-coeff 0.001 \
    --moe-router-pre-softmax \
    --norm-topk-prob
"

OPTIMIZE_ARGS="
    --use-flash-attn \
    --use-rotary-position-embeddings \
    --use-flash-fusion \
    --no-masked-softmax-fusion \
    --use-distributed-optimizer \
    --accumulate-bf16 \
    --moe-alltoall-overlap-comm \
    --optimizer-cpu-offload \
    --optimizer-offload-fraction 1.0 \
    --recompute-granularity full \
    --recompute-method block \
    --recompute-num-layers 0 \
    --granular-recompute-norm \
    --granular-recompute-norm-num-layers-list 24 0 \
    --granular-recompute-activation-func \
    --granular-recompute-activation-func-num-layers-list 24 0 \
"

TRAIN_ARGS="
    --micro-batch-size 1 \
    --global-batch-size 1024 \
    --lr 1e-5 \
    --lr-decay-style cosine \
    --min-lr 1e-6 \
    --weight-decay 1e-1 \
    --lr-warmup-fraction 0.01 \
    --attention-dropout 0.0 \
    --init-method-std 0.01 \
    --hidden-dropout 0.0 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --initial-loss-scale 4096 \
    --bf16 \
    --train-iters ${TRAIN_ITERS} \
    --seq-length ${SEQ_LENGTH} \
"

MODEL_PARALLEL_ARGS="
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --context-parallel-size ${CP} \
    --expert-model-parallel-size ${EP} \
    --sequence-parallel \
"

GPT_ARGS="
    --qk-layernorm \
    --tokenizer-model ${TOKENIZER_PATH} \
    --max-position-embeddings ${SEQ_LENGTH} \
    --num-layers 48 \
    --hidden-size 2048 \
    --ffn-hidden-size 6144 \
    --num-attention-heads 32 \
    --kv-channels 128 \
    --tokenizer-type HuggingFaceTokenizer \
    --rotary-base 1000000 \
    --untie-embeddings-and-output-weights \
    --disable-bias-linear \
    --position-embedding-type rope \
    --normalization RMSNorm \
    --swiglu \
    --attention-softmax-in-fp32 \
    --group-query-attention \
    --num-query-groups 4 \
    --norm-epsilon 1e-6 \
"

DATA_ARGS="
    --data-path $DATA_PATH \
    --split 100,0,0
"

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval ${TRAIN_ITERS} \
    --eval-interval ${TRAIN_ITERS} \
    --eval-iters 0 \
    --no-load-optim \
    --no-load-rng
"

torchrun $DISTRIBUTED_ARGS ../../pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $MOE_ARGS \
    $OUTPUT_ARGS \
    $OPTIMIZE_ARGS \
    $TRAIN_ARGS \
    $MODEL_PARALLEL_ARGS

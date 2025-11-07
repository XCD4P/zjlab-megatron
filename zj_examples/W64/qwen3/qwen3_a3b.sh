#!/bin/bash
unset PROBING
set -eo pipefail
pip install tensorboard

ipcs -m | awk '$4 == 666 {print $2}' | while read shmid; do
    ipcrm -m $shmid
    echo "Deleted shared memory segment with ID: $shmid"
done  
CURRENT_DIR="$( cd "$( dirname "$0" )" && pwd )"
export MEGATRON_LM_PATH=/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/workspace/metax-megatron-0.12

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
export MCCL_MAX_NCHANNELS=16
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MCCL_IB_HCA=mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5

GPUS_PER_NODE=8
NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
WORLD_SIZE=$(($GPUS_PER_NODE*$NNODES))

TOKENIZED_MODEL=${TOKENIZED_MODEL:-/mnt/gxnbdrw-2/gxnbdrw-2/model/Qwen3-30B-A3B}
DATASET_PATH=${DATASET_PATH:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/qwen3-cpt/merged}
# DATASET_FILE=/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/qwen3-cpt/qwen_cpt.datalist
# DATASET_PATH="$(grep -v '^#' ${DATASET_FILE})"
TP=${TP:-1}
PP=${PP:-4}
CP=${CP:-4}
EP=${EP:-2}
GLOBAL_BATCH_SIZE=${GBS:-256}
SEQ_LEN=${SEQ_LEN:-32768}
MAX_POSITION_EMBEDDING=40960
# SEQ_LEN=${SEQ_LEN:-4096}
AC=${AC:-full}
MP_AC_LAYERS=${MP_AC_LAYERS:-8}
RECOMPUTE_METHOD=${RECOMPUTE_METHOD:-block}
if [ $AC = full ]; then
    activation_checkpoint_options=" \
        --recompute-method ${RECOMPUTE_METHOD} \
        --recompute-num-layers ${MP_AC_LAYERS} \
        --recompute-granularity full"
elif [ $AC = none ]; then
    activation_checkpoint_options=" \
    "
elif [ $AC = offload ]; then
    activation_checkpoint_options=" \
        --cpu-offloading \
        --cpu-offloading-num-layers ${MP_AC_LAYERS}"
    if [ $TP_COMM_OVERLAP -eq 1 ]; then
        echo "Disable --overlap-grad-reduce and --overlap-param-gather when cpu offloading is on..."
        comm_overlap_option="\
            --tp-comm-overlap"
    else
        echo "Disable --overlap-grad-reduce and --overlap-param-gather when cpu offloading is on..."
        comm_overlap_option=""
    fi
fi



TOTAL_TOKENS=35185279426
TRAIN_SAMPLES="$((${TOTAL_TOKENS}/${SEQ_LEN}))"
TRAIN_ITERS=$(( ${TOTAL_TOKENS} / ${GLOBAL_BATCH_SIZE} / ${SEQ_LEN} ))
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-0}
SAVE_INTERVAL=${SAVE_INTERVAL:-400}
EXIT_INTERVAL=${EXIT_INTERVAL:-$TRAIN_ITERS}

OUTPUT_BASEPATH=${OUTPUT_DIR}
PREFIX="021-MOE-${MODEL_SIZE}"
mkdir -p "${OUTPUT_BASEPATH}/checkpoint/"
mkdir -p "${OUTPUT_BASEPATH}/tf_logs/"
mkdir -p "${OUTPUT_BASEPATH}/log/"
current_time=$(date "+%Y.%m.%d-%H.%M")
NAME="${PREFIX}-tp-${TP}-pp-${PP}-ep-${EP}-gbs-${GLOBAL_BATCH_SIZE}"
# ckpt
SAVED_PRETRAIN_CHECKPOINT_PATH="${OUTPUT_BASEPATH}/checkpoint/${NAME}"
mkdir -p ${SAVED_PRETRAIN_CHECKPOINT_PATH}
echo $SAVED_PRETRAIN_CHECKPOINT_PATH
# log
LOG_PATH_NAME="${OUTPUT_BASEPATH}/log/${NAME}_${current_time}"
mkdir -p ${LOG_PATH_NAME}
LOG_FILE=${LOG_PATH_NAME}/node_${NODE_RANK}.log
# tensorboard
TENSORBOARD_DIR="${OUTPUT_BASEPATH}/tf_logs/${NAME}_${current_time}"
mkdir -p ${TENSORBOARD_DIR}

DISTRIBUTED_ARGS="
    --nproc_per_node $GPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

SAVE_CKPT=${SAVE_CKPT:-true}
if [ $SAVE_CKPT = true ]; then
    save_ckpt_options=" \
        --save ${SAVED_PRETRAIN_CHECKPOINT_PATH} \
        --ckpt-format torch_dist \
        "
fi

CHECKPOINT_LOAD_PATH=${CHECKPOINT_LOAD_PATH:-$SAVED_PRETRAIN_CHECKPOINT_PATH}
if [ $CHECKPOINT_LOAD_PATH != none ]; then
    load_options=" \
        --load ${CHECKPOINT_LOAD_PATH} \
        --auto-detect-ckpt-format"
fi

MOE_ARGS="
    --num-experts 128 \
    --moe-router-topk 8 \
    --moe-router-load-balancing-type aux_loss \
    --moe-ffn-hidden-size 768 \
    --moe-grouped-gemm \
    --moe-use-legacy-grouped-gemm \
    --moe-permute-fusion \
    --moe-token-dispatcher-type alltoall \
    --moe-aux-loss-coeff 0.005 \
    --moe-z-loss-coeff 0.002 \
    --moe-layer-freq 1 \
    --moe-per-layer-logging \
    --moe-router-pre-softmax \
    --norm-topk-prob \
"

OPTIMIZE_ARGS="
    --use-flash-attn \
    --use-rotary-position-embeddings \
    --use-flash-fusion \
    --no-masked-softmax-fusion \
    --use-distributed-optimizer \
    --use-sdma-grad-comm \
    --moe-alltoall-overlap-comm \
"

TRAIN_ARGS="
    --micro-batch-size 1 \
    --global-batch-size ${GLOBAL_BATCH_SIZE} \
    --lr 1e-5 \
    --min-lr 1e-6 \
    --lr-decay-style cosine \
    --weight-decay 1e-1 \
    --lr-warmup-fraction 0.1 \
    --attention-dropout 0.0 \
    --init-method-std 0.01 \
    --hidden-dropout 0.0 \
    --clip-grad 1.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --initial-loss-scale 4096 \
    --bf16 \
    --train-iters ${TRAIN_ITERS} \
    --seq-length ${SEQ_LEN} \
    --exit-interval ${EXIT_INTERVAL} \
    --distributed-timeout-minutes 60 \
    --pipline-num-layers-list 10 14 14 10 \
    --recompute-num-layers-list 9 12 11 8 \
"
    # --recompute-num-layers-list 8 11 10 7 \

MODEL_PARALLEL_ARGS="
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --context-parallel-size ${CP} \
    --expert-model-parallel-size ${EP} \
    --sequence-parallel \
"

GPT_ARGS="
    --qk-layernorm \
    --tokenizer-model ${TOKENIZED_MODEL} \
    --max-position-embeddings ${MAX_POSITION_EMBEDDING}\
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
    --attention-backend flash
"

DATA_ARGS="
    --data-path $DATASET_PATH \
    --split 100,0,0
"

OUTPUT_ARGS="
    --log-interval 1 \
    --tensorboard-dir ${TENSORBOARD_DIR} \
    --tensorboard-queue-size 1 \
    --log-timers-to-tensorboard \
    --log-validation-ppl-to-tensorboard \
    --save-interval ${SAVE_INTERVAL} \
    --eval-interval ${TRAIN_ITERS} \
    --eval-iters 0 \
    --no-save-optim \
    --no-save-rng \
"
    # --no-load-optim \
    # --no-load-rng \
    # --auto-detect-ckpt-format \
    # --ckpt-format torch_dist \
    # --save ${SAVED_PRETRAIN_CHECKPOINT_PATH}
    # --load ${LOAD_CHECKPOINT} \
# LOAD_CHECKPOINT="/mnt/gxnbdrw-2/gxnbdrw-2/model/Qwen3-30B-A3B-Megatron"

data_cache_options=" \
      --data-cache-path $OUTPUT_BASEPATH/qwen3-a3b/data_cache"

if [[ -z ${LOG_FILE} ]];then
  LOG_FILE=${LOG_DIR}/${LOG_NAME}
fi        

cmd="torchrun $DISTRIBUTED_ARGS ../../pretrain_gpt.py \
    $GPT_ARGS \
    $DATA_ARGS \
    $MOE_ARGS \
    $OUTPUT_ARGS \
    $OPTIMIZE_ARGS \
    $TRAIN_ARGS \
    $MODEL_PARALLEL_ARGS \
    $activation_checkpoint_options \
    $data_cache_options \
    $load_options \
    $save_ckpt_options \
    2>&1 | tee ${LOG_FILE}"
echo $cmd
eval $cmd

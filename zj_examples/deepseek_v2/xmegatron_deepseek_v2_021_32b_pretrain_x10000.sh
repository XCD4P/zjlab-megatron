#!/bin/bash
export GPUS_PER_NODE=8
export NUM_NODES=${NUM_NODES:-1}
export MASTER_ADDR=${MASTER_ADDR:-"localhost"}
export NODE_RANK=${RANK:-0}
export MASTER_PORT=12356
export RECOMPUTE_LAYERS=0

set -u
    CURRENT_TIME=$(date "+%Y-%m-%d_%H:%M:%S")
    TP_SIZE=${TP:-1}
    PP_SIZE=${PP:-2}
    EP_SIZE=${EP:-4}
    (( WORLD_SIZE=$GPUS_PER_NODE * $NUM_NODES))
    MICRO_BATCH_SIZE=1
    NUM_MICROBATCHES=16
    GLOBAL_BATCH_SIZE=1024
    (( DP_SIZE = $WORLD_SIZE / ($TP_SIZE * $PP_SIZE) ))
    WORK_HOME="$PWD"
    PATCH_HOME="$PWD"/../..
    EXPNAME="tp${TP_SIZE}_pp${PP_SIZE}_ep${EP_SIZE}_dp${DP_SIZE}_mbs${MICRO_BATCH_SIZE}_numbs${NUM_MICROBATCHES}_gbs${GLOBAL_BATCH_SIZE}_gpus${WORLD_SIZE}"
    DATA_PATH=${DATA_PATH:-"/mnt/x10000/002266/datasets/deepseekv2_datasets/mmap_deepseekv2_datasets_text_document"}
    TOKENIZED_MODEL=${TOKENIZED_MODEL:-"/mnt/x10000/002266/models/DeepSeek-V2-Lite"}
    RDZV_ID=$CURRENT_TIME
set +u
# export ENABLE_PROFILER=1
# export PROFILER_FREQ=4
# export PROFILER_WARMUP_STEPS=3
# export MUSA_LAUNCH_BLOCKING=1
# export PROFILER_PROFILE_MEMORY=1

export OMP_NUM_THREADS=4
export MUSA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
export MUSA_KERNEL_TIMEOUT=3200000
export ACCELERATOR_BACKEND="musa"
export MCCL_PROTOS=2
export MCCL_ALGOS=1
# export MCCL_CHECK_POINTERS=0
# export MCCL_MIN_NCHANNELS=22
# export CUDA_DEVICE_MAX_CONNECTIONS=1
export MCCL_BUFFSIZE=20971520
export MUSA_BLOCK_SCHEDULE_MODE=1
export MCCL_IB_GID_INDEX=3
export MCCL_NET_SHARED_BUFFERS=0

export CUDA_DEVICE_MAX_CONNECTIONS=1
# export MUSA_BLOCK_ARBITRATION_MODE=2

# MEGATRON_PATH=${PATCH_HOME}/../Megatron-LM
# MEGATRON_PATH=/mnt/scytestlst/002142/mt-megatron/requirements/Megatron-LM
ROOT_DIR=$( dirname -- "$( readlink -f -- "$0"; )"; )
ROOT_DIR=$(realpath "${ROOT_DIR}/../../..") 
echo $ROOT_DIR

MEGATRON_PATH=${ROOT_DIR}
export PYTHONPATH=${MEGATRON_PATH}/zjlab-megatron:${MEGATRON_PATH}/zjlab-megatron/Megatron/Megatron-LM-0.12:/home:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH}
# if [ ! -d "${MEGATRON_PATH}/build" ]; then
#     cd "${MEGATRON_PATH}"
#     python setup.py build_ext --inplace
#     cd -
# fi


# 021-32B最新参数
HIDDEN_SIZE=2048
NUM_ATTN_HEADS=32
# 021-32B 为40层
NUM_LAYERS=40
INTERMEDIATE_SIZE=12288
MOE_INTERMEDIATE_SIZE=1536
MAX_POSITION_EMBEDDINGS=4096
Q_LORA_RANK=1536
KV_LORA_RANK=512
QK_NOPE_HEAD_DIM=128
QK_ROPE_HEAD_DIM=64
V_HEAD_DIM=128
ROPE_THETA=10000
SCALE_FACTOR=1
NUM_EXPERTS=80
ROUTER_TOPK=7
NUM_SHARED_EXPERTS=1
MOE_LAYER_FREQ=1
MOE_FIRST_K_DENSE_REPLACE=1
RMS_NORM_EPS=1e-6

MOE_LAYER_FREQ=$(python -c "print('([0]*1+[1]*{})*1'.format(${NUM_LAYERS}-1))")
NUM_LAYERS_MINUS_ONE=$((NUM_LAYERS - 1))
MOE_LAYER_FREQ="([0]*1+[1]*${NUM_LAYERS_MINUS_ONE})*1"

DISTRIBUTED_ARGS=(
    --nproc_per_node $GPUS_PER_NODE 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT
    --log_dir $WORK_HOME/output_log/$RDZV_ID/$EXPNAME
    --redirects 1
)

MODEL_ARGS=(
    --num-layers $NUM_LAYERS  # 60 
    --hidden-size ${HIDDEN_SIZE}
    --num-attention-heads $NUM_ATTN_HEADS
    --seq-length 4096 
    --max-position-embeddings $MAX_POSITION_EMBEDDINGS
    --norm-epsilon $RMS_NORM_EPS
    --attention-dropout 0.0 
    --hidden-dropout 0.0 
    --disable-bias-linear 
    --vocab-size 102400 
    --ffn-hidden-size $INTERMEDIATE_SIZE
    --position-embedding-type rope 
    # --use-rotary-position-embeddings
    #--no-position-embedding 
    # 匹配
    --rotary-base ${ROPE_THETA} 
    --rotary-scaling-factor ${SCALE_FACTOR} 
    # --no-position-embedding 
    --swiglu 
    --normalization RMSNorm
    --untie-embeddings-and-output-weights
    # 匹配
    # --cross-entropy-loss-fusion
)

# 24414062 1T
TRAINING_ARGS=(
    --lr-warmup-iters 0
    --seed 42 
    --micro-batch-size $MICRO_BATCH_SIZE 
    --global-batch-size $GLOBAL_BATCH_SIZE  
    # --train-samples 24414062 
    --train-iters 10000
    --init-method-std  0.006 # 0.02 in HF config, but 0.006 in the paper 
    --use-mcore-models 
    # 匹配
    # --no-gradient-accumulation-fusion
    --no-bias-dropout-fusion
    # --no-bias-swiglu-fusion
    --use-distributed-optimizer 
    --use-flash-attn 
    # 匹配
    # --sequence-parallel 
    --recompute-granularity full 
    --recompute-method block 
    --recompute-num-layers ${RECOMPUTE_LAYERS}
    --distributed-backend nccl
    --multi-latent-attention
    --qk-layernorm



    # --attn-recompute
    # --recompute-variance
    # --mlp-recompute
)

MLA_ARGS=(
    --q-lora-rank ${Q_LORA_RANK} 
    --kv-lora-rank ${KV_LORA_RANK} 
    --qk-head-dim ${QK_NOPE_HEAD_DIM} 
    --qk-pos-emb-head-dim ${QK_ROPE_HEAD_DIM} 
    --v-head-dim ${V_HEAD_DIM} 
)

REGULARIZATION_ARGS=(
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --clip-grad 1.0 
)

WARMUP_STEPS=2000
WARMUP_SAMPLES=$((WARMUP_STEPS * GLOBAL_BATCH_SIZE))

LEARNING_RATE_ARGS=(
    --lr 3.2e-4 
    --lr-decay-style cosine 
    # --lr-warmup-samples ${WARMUP_SAMPLES} 
    --min-lr 3.2e-05 
    --initial-loss-scale 65536 
    --min-loss-scale 1.0 
)

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size $TP_SIZE  
	--pipeline-model-parallel-size $PP_SIZE 
)

MIXED_PRECISION_ARGS=(
    --bf16 
    --attention-softmax-in-fp32 
    --no-masked-softmax-fusion 
    --accumulate-allreduce-grads-in-fp32
    # 匹配
    #--grad-reduce-in-bf16
)

DATA_ARGS=(
    --data-path $DATA_PATH
    --tokenizer-type NullTokenizer
    # --tokenizer-model ${TOKENIZED_MODEL}
    --split 1
)

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    # --transformer-impl local
    # --fp8-format hybrid
    # --fp8-param-gather
)

NUM_LAYERS=$(echo "${MODEL_ARGS[@]}" | grep -oP '(?<=--num-layers )\d+')
NUM_LAYERS_MINUS_ONE=$((NUM_LAYERS - 1))
MOE_LAYER_FREQ="([0]*1+[1]*${NUM_LAYERS_MINUS_ONE})*1"

EXPNAME="${EXPNAME}_recompute_layers_${RECOMPUTE_LAYERS}"
EXPNAME="${EXPNAME}_NUM_LAYERS_${NUM_LAYERS}"
EXPNAME="${EXPNAME}_HIDDEN_SIZE_${HIDDEN_SIZE}"
for arg in "${TRANSFORMER_ENGINE_ARGS[@]}"; do
    if [[ "$arg" == "--fp8-format" ]]; then
        EXPNAME="${EXPNAME}_--fp8"
        break  # 找到后立即退出循环
    fi
done

for arg in "${TRAINING_ARGS[@]}"; do
    if [[ "$arg" == "--recompute-variance" ]]; then
        EXPNAME="${EXPNAME}_--recompute-variance"
        break  # 找到后立即退出循环
    fi
done
EXPNAME="${EXPNAME}_recompute_layers_${RECOMPUTE_LAYERS}nnodes{$NUM_NODES}"
CHECKPOINT_PATH=$WORK_HOME/checkpoints/$EXPNAME
mkdir -p $CHECKPOINT_PATH

LOG_PATH=$WORK_HOME/logs/$EXPNAME
mkdir -p $LOG_PATH
cp $0 $LOG_PATH/
TB_PATH=$WORK_HOME/tboard/$EXPNAME
mkdir -p $TB_PATH
WB_PATH=$WORK_HOME/wandb/$EXPNAME
mkdir -p $WB_PATH



EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --log-throughput
    --log-timers-to-tensorboard
    --save-interval 100000 
    --eval-interval 1
    --save $CHECKPOINT_PATH 
    --load $CHECKPOINT_PATH 
    --eval-iters 0
    --tensorboard-dir $TB_PATH 
)



MOE_ARGS=(
    --num-experts $NUM_EXPERTS
    --expert-model-parallel-size $EP_SIZE
    --moe-token-dispatcher-type alltoall
    # 匹配
    # --moe-router-num-groups $EP_SIZE
    # --moe-router-group-topk 1
    --moe-router-load-balancing-type aux_loss
    #匹配
    # --moe-router-load-balancing-type seq_aux_loss
    --moe-router-topk $ROUTER_TOPK
    # --moe-router-pre-softmax #deepseek use pre-softmax
    --moe-router-score-function softmax
    # --moe-router-norm-topk-prob
    --moe-router-topk-scaling-factor 2.643 # pre-softmax need scaling
    --moe-aux-loss-coeff 0.001
    # 匹配
    # --moe-expert-capacity-factor 1
    # --moe-device-level-capacity
    # --moe-device-level-aux-loss-coeff 5e-2 
    # --moe-comm-aux-loss-coeff 2e-2
    --moe-ffn-hidden-size $MOE_INTERMEDIATE_SIZE  #1536到768
    --moe-shared-expert-intermediate-size $((${MOE_INTERMEDIATE_SIZE} * ${NUM_SHARED_EXPERTS} ))
    --moe-layer-freq $MOE_LAYER_FREQ
    --moe-grouped-gemm
    --moe-permute-fusion
)


    
# --moe-z-loss-coeff 1e-3
# --moe-expert-capacity-factor 4.0 
# --moe-pad-expert-input-to-capacity
# if [ -n "${WANDB_API_KEY}" ]; then
#     EVAL_AND_LOGGING_ARGS+=(
#         --wandb-project ${WANDB_PROJECT:-"Mixtral-Finetuning"}
#         --wandb-exp-name ${WANDB_NAME:-"Mixtral_8x7B"} 
#     )
# fi

cmd="torchrun ${DISTRIBUTED_ARGS[@]} $WORK_HOME/pretrain_deepseekv2.py \
        ${MODEL_ARGS[@]} \
        ${TRAINING_ARGS[@]} \
        ${REGULARIZATION_ARGS[@]}
        ${LEARNING_RATE_ARGS[@]} \
        ${MODEL_PARALLEL_ARGS[@]} \
        ${MIXED_PRECISION_ARGS[@]}
        ${DATA_ARGS[@]} \
        ${MOE_ARGS[@]} \
        ${MLA_ARGS[@]} \
        ${EVAL_AND_LOGGING_ARGS[@]} \
        ${TRANSFORMER_ENGINE_ARGS[@]}
    "
echo $cmd
$cmd

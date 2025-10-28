#!/bin/bash
set -eo pipefail
# pip install tensorboard

ipcs -m | awk '$4 == 666 {print $2}' | while read shmid; do
    ipcrm -m $shmid
    echo "Deleted shared memory segment with ID: $shmid"
done  

export MACA_PATH=/opt/maca
export MACA_CLANG_PATH=${MACA_PATH}/mxgpu_llvm/bin
export MACA_CLANG=${MACA_PATH}/mxgpu_llvm
export DEVINFO_ROOT=${MACA_PATH}
export CUCC_PATH=${MACA_PATH}/tools/cu-bridge
export CUDA_PATH=${CUCC_PATH}
export PATH=${CUCC_PATH}:${MACA_PATH}/bin:${MACA_CLANG}/bin:${PATH}
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/ompi/lib:$LD_LIBRARY_PATH

export CUDA_DEVICE_MAX_CONNECTIONS=1
export MACA_SMALL_PAGESIZE_ENABLE=1
export SET_DEVICE_NUMA_PREFERRED=1
export MAX_JOBS=20
export PYTORCH_ENABLE_SAME_RAND_A100=1
# export NVTE_FLASH_ATTN=0
# export NVTE_FUSED_ATTN=0
# export MCCL_SOCKET_IFNAME=ens20f0np0
# export GLOO_SOCKET_IFNAME=ens20f0np0
#
# solve no nccl timeout in compiling fused kernels wait
export NCCL_ASYNC_ERROR_HANDLING=3
export MCCL_SOCKET_IFNAME=bond0
export GLOO_SOCKET_IFNAME=bond0
export MCCL_IB_HCA=mlx5_bond_2,mlx5_bond_3,mlx5_bond_4,mlx5_bond_5
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MACA_DIRECT_DISPATCH=1

export MCCL_MAX_NCHANNELS=16
#-------------------------------------------------------------------
# echo `python /mnt/gxnbdrw-2/gxnbdrw-2/m01119/Megatron-LM-0.10.0/examples/get_ip.py`
ENV=dsw
ROOT_DIR=$( dirname -- "$( readlink -f -- "$0"; )"; )
ROOT_DIR=$(realpath "${ROOT_DIR}/../..") #zjlab-megatron
echo $ROOT_DIR

cat "${ROOT_DIR}/version.txt"

MEGATRON_PATH=${ROOT_DIR}
export PYTHONPATH=${MEGATRON_PATH}/:${MEGATRON_PATH}/Megatron/Megatron-LM-core_r0.10.0
MODEL_SIZE=${MODEL_SIZE:-236B}
MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-4096}
LR=3.2e-4
MIN_LR=3.2e-05
SEQ_LEN=${SEQ_LEN:-4096}
PAD_LEN=${SEQ_LEN}
LR_DECAY_STYLE=cosine
WEIGHT_DECAY=0.1
EXTRA_VOCAB_SIZE=2400
TP=${TP:-1}
PP=${PP:-8}
CP=${CP:-1}
EP=${EP:-8}
AC=${AC:-full}
RECOMPUTE_METHOD=${RECOMPUTE_METHOD:-block}
MP_AC_LAYERS=${MP_AC_LAYERS:-0}
TASK=pretrain # pretrain/sft
DATASET_TYPE=mmap # mmap/raw
SAVE_INTERVAL=${SAVE_INTERVAL:-50}
# DATA_DIR=/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/jingdu/data
# DATASET_PATH="${DATA_DIR}/math-starcode-10B_text_document \
# 	${DATA_DIR}/math_code_text_document \
# 	${DATA_DIR}/math_web_text_document"
# TOKENIZED_MODEL=${TOKENIZED_MODEL:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/jingdu/tokenizer}

TOKENIZED_MODEL=${TOKENIZED_MODEL:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/jingdu/tokenizer}
DATASET_PATH=${DATASET_PATH:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/jingdu/data/math-starcode-10B_text_document}
VALID_DATASET_PATH=${DATASET_PATH}

OUTPUT_BASEPATH=${OUTPUT_DIR}

MP_SFT_PACKING=false
CPT_CONTINUE=${CPT_CONTINUE:-false}
ASYNC_SAVE=false
USE_VIRTUAL_PP=false
USE_SWA=false
USE_FP8=false
PR=${PR:-bf16}
DO=true
FL=true
SP=false
TE=true
OPTIMIZER_OFFLOAD=false
SAVE_CKPT=${SAVE_CKPT:-true}
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_IB_GID_INDEX=3
if [ $ENV = dsw ]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0,1,2,3,4,5,6,7"}
    GPUS_PER_NODE=`echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}'`
    # Change for multinode config
    MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
    NODE_RANK=${RANK:-0}
    if [ "$NODE_RANK" -eq 0 ] && [ $MASTER_ADDR = "localhost" ]; then
            MASTER_ADDR=${POD_NAME}
    fi
    #echo "MASTER_ADDR is ${MASTER_ADDR}"
    NNODES=${WORLD_SIZE:-1}
    GPUS_PER_NODE=${TQ_GPU_NUM:-8}
    MASTER_PORT=${MASTER_PORT:-9988}

elif [ $ENV = dlc ]; then
NNODES=${WORLD_SIZE}
NODE_RANK=${RANK:-0}
GPUS_PER_NODE=${TQ_GPU_NUM}
fi

DISTRIBUTED_ARGS="--nproc_per_node $GPUS_PER_NODE --nnodes $NNODES --node_rank $NODE_RANK --master_addr $MASTER_ADDR --master_port $MASTER_PORT"


if [ $USE_FP8 = true ]; then
    PR=fp8
fi


if echo "${DATASET_PATH}" | grep -q -E '\.txt$'
then
    DATASET_FILE=$DATASET_PATH
    DATASET_PATH="$(grep -v '^#' ${DATASET_FILE})"
    data_cache_options=" \
        --data-cache-path $OUTPUT_BASEPATH/data_cache"
else
    data_cache_options=" \
            "
fi
data_cache_options=" \
    --data-cache-path $OUTPUT_BASEPATH/deepseek-v2-021-32b/data_cache"


if [ $DATASET_TYPE = mmap ]; then
    dataset_type_options=" \
		    --dataset LLama-Pretrain-Idxmap \
        --data-path ${DATASET_PATH}"
elif [ $DATASET_TYPE = raw ]; then
    dataset_type_options=" \
        --train-data-path ${DATASET_PATH} \
        --valid-data-path ${VALID_DATASET_PATH} \
        --dataloader-type cyclic \
        --dataset LLama-SFT-Raw "
fi

if [ $MODEL_SIZE = 32B ]; then
HIDDEN_SIZE=2048
NUM_ATTN_HEADS=32
NUM_LAYERS=40
INTERMEDIATE_SIZE=12288
MOE_INTERMEDIATE_SIZE=1536
MAX_POSITION_EMBEDDINGS=4096
Q_LORA_RANK=1536
KV_LORA_RANK=512
QK_NOPE_HEAD_DIM=128
QK_ROPE_HEAD_DIM=64
V_HEAD_DIM=128
SCALE_FACTOR=1.0
ROPE_THETA=10000
NUM_EXPERTS=80
RMS_NORM_EPS=1e-6
ROUTER_TOPK=7
NUM_SHARED_EXPERTS=1
MOE_LAYER_FREQ=1
moe_options=" \
    --moe-ffn-hidden-size ${MOE_INTERMEDIATE_SIZE} \
    --moe-router-topk ${ROUTER_TOPK} \
    --num-experts ${NUM_EXPERTS} \
    --moe-layer-freq ${MOE_LAYER_FREQ} \
    --moe-aux-loss-coeff 0.001 \
    --moe-shared-expert-intermediate-size $((${MOE_INTERMEDIATE_SIZE} * ${NUM_SHARED_EXPERTS} )) \
    --expert-model-parallel-size ${EP} \
    --q-lora-rank ${Q_LORA_RANK} \
    --kv-lora-rank ${KV_LORA_RANK} \
    --qk-head-dim ${QK_NOPE_HEAD_DIM} \
    --qk-pos-emb-head-dim ${QK_ROPE_HEAD_DIM} \
    --v-head-dim ${V_HEAD_DIM} \
    --moe-router-load-balancing-type aux_loss \
    --moe-router-pre-softmax \
    --moe-router-topk-scaling-factor 2.643
    "

elif [ $MODEL_SIZE = MINI ]; then
HIDDEN_SIZE=2048
NUM_ATTN_HEADS=16
NUM_LAYERS=8
INTERMEDIATE_SIZE=10944
MOE_INTERMEDIATE_SIZE=1408
MAX_POSITION_EMBEDDINGS=2048
Q_LORA_RANK=1536
KV_LORA_RANK=512
QK_NOPE_HEAD_DIM=128
QK_ROPE_HEAD_DIM=64
V_HEAD_DIM=128
ROPE_THETA=10000
SCALE_FACTOR=1.0
NUM_EXPERTS=64
ROUTER_TOPK=6
NUM_SHARED_EXPERTS=2
MOE_LAYER_FREQ=1
MOE_FIRST_K_DENSE_REPLACE=1
RMS_NORM_EPS=1e-6
moe_options=" \
    --moe-ffn-hidden-size ${MOE_INTERMEDIATE_SIZE} \
    --moe-router-topk ${ROUTER_TOPK} \
    --num-experts ${NUM_EXPERTS} \
    --moe-layer-freq ${MOE_LAYER_FREQ} \
    --moe-aux-loss-coeff 0.001 \
    --moe-shared-expert-intermediate-size $((${MOE_INTERMEDIATE_SIZE} * ${NUM_SHARED_EXPERTS} )) \
    --expert-model-parallel-size ${EP} \
    --q-lora-rank ${Q_LORA_RANK} \
    --kv-lora-rank ${KV_LORA_RANK} \
    --qk-head-dim ${QK_NOPE_HEAD_DIM} \
    --qk-pos-emb-head-dim ${QK_ROPE_HEAD_DIM} \
    --v-head-dim ${V_HEAD_DIM} \
    --moe-router-load-balancing-type aux_loss \
    --moe-router-pre-softmax \
    --moe-router-topk-scaling-factor 2.643"

elif [ $MODEL_SIZE = 236B ]; then

HIDDEN_SIZE=5120
NUM_ATTN_HEADS=128
NUM_LAYERS=60
INTERMEDIATE_SIZE=12288
MOE_INTERMEDIATE_SIZE=1536
MAX_POSITION_EMBEDDINGS=4096
YARN_MAX_POSITION_EMBEDDING=4096
Q_LORA_RANK=1536
KV_LORA_RANK=512
QK_NOPE_HEAD_DIM=128
QK_ROPE_HEAD_DIM=64
V_HEAD_DIM=128
ROPE_THETA=10000
SCALE_FACTOR=1
NUM_EXPERTS=160
ROUTER_TOPK=6
NUM_SHARED_EXPERTS=2
MOE_LAYER_FREQ=1
MOE_FIRST_K_DENSE_REPLACE=1
RMS_NORM_EPS=1e-6

moe_options=" \
    --moe-ffn-hidden-size ${MOE_INTERMEDIATE_SIZE} \
    --moe-router-topk ${ROUTER_TOPK} \
    --num-experts ${NUM_EXPERTS} \
    --moe-layer-freq ${MOE_LAYER_FREQ} \
    --moe-aux-loss-coeff 0.001 \
    --moe-shared-expert-intermediate-size $((${MOE_INTERMEDIATE_SIZE} * ${NUM_SHARED_EXPERTS} )) \
    --expert-model-parallel-size ${EP} \
    --q-lora-rank ${Q_LORA_RANK} \
    --kv-lora-rank ${KV_LORA_RANK} \
    --qk-head-dim ${QK_NOPE_HEAD_DIM} \
    --qk-pos-emb-head-dim ${QK_ROPE_HEAD_DIM} \
    --v-head-dim ${V_HEAD_DIM} \
    --moe-router-load-balancing-type aux_loss \
    --pipline-num-layers-list \"([7]*4+[8]*4) \"
    --recompute-num-layers-list \"([6]*3+[5]*1+[6]*1+[5]*1+[3]*1+[0]*1) \"
    --yarn-max-position-embeddings ${YARN_MAX_POSITION_EMBEDDING} \
    "
    # pp16 recompute layers config
    # --recompute-num-layers-list \"([1]*1+[2]*2+[3]*5+[2]*7+[0]*1) \"
fi

if [ ${PP} -gt 1 ] && [ ${USE_VIRTUAL_PP} = true ]; then
    if [ $((NUM_LAYERS % PP)) -eq 0 ] && [ $((NUM_LAYERS / PP % 4)) -eq 0 ]; then
        VIRTUAL_PP=$((NUM_LAYERS / PP / 4))
        virtual_pp_options="--num-layers-per-virtual-pipeline-stage ${VIRTUAL_PP}"
    elif [ $((NUM_LAYERS % PP)) -eq 0 ] && [ $((NUM_LAYERS / PP % 2)) -eq 0 ]; then
        VIRTUAL_PP=$((NUM_LAYERS / PP / 2))
        virtual_pp_options="--num-layers-per-virtual-pipeline-stage ${VIRTUAL_PP}"
    else
        virtual_pp_options=""
    fi
else
    virtual_pp_options=""
fi

# comm_overlap_option=""
comm_overlap_option="\
    --overlap-grad-reduce \
    "
    # --overlap-param-gather"

if [ -z ${MP_AC_LAYERS} ];then
    MP_AC_LAYERS=1
fi

if [ $AC = full ]; then
    # _check=$(( ($NUM_LAYERS / $PP) % ${MP_AC_LAYERS} ))
    # if [ $_check != 0 ]; then
    #     echo "the num layers per pp rank must be a multiple of the recompute layers."
    #     exit -1
    # fi
    activation_checkpoint_options=" \
            --recompute-method ${RECOMPUTE_METHOD} \
            --recompute-num-layers ${MP_AC_LAYERS} \
            --recompute-granularity full"
elif [ $AC = sel ]; then
    activation_checkpoint_options=" \
        --recompute-activations"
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

if [ $PR = fp16 ]; then
            # --loss-scale 16384 \
    pr_options=" \
          --initial-loss-scale 16384 \
          --fp16 \
          --apply-query-key-layer-scaling"
    export NVTE_APPLY_QK_LAYER_SCALING=1
elif [ $PR = bf16 ]; then
    pr_options=" \
        --bf16"
elif [ $PR = fp8 ]; then
    pr_options=" \
        --bf16 \
        --fp8-format hybrid \
        --fp8-amax-compute-algo max \
        --fp8-amax-history-len 1024"
fi

if [ $OPTIMIZER_OFFLOAD != false ] && [ $DO = false ]; then
    echo "Offload optimizer is valid only if \$DO=true"
    DO=true
fi

if [ $DO = true ]; then
    do_options=" \
       --use-distributed-optimizer"

elif [ $DO = false ]; then
    do_options=" \
                    "
fi

if [ $FL = true ]; then
    flash_options=" \
		    --use-flash-attn"

elif [ $FL = false ]; then
    flash_options=" \
                    "
fi


if [ $FL = true ]; then
    export NVTE_FLASH_ATTN=1 NVTE_FUSED_ATTN=0
elif [ $FL = false ]; then
    export NVTE_FLASH_ATTN=0 NVTE_FUSED_ATTN=1
fi

if [ $TE = true ]; then
    te_options=" \
		    --transformer-impl transformer_engine"

elif [ $TE = false ]; then
    te_options=" \
        --transformer-impl local"
fi

if [ $SP = true ] && [ $TP -gt 1 ]; then
    sp_options=" \
        --sequence-parallel"

elif [ $SP = false ]; then
    sp_options=" \
                    "
fi


if [ -z ${MP_SFT_PACKING} ]; then
    MP_SFT_PACKING=false
fi

if [ ${MP_SFT_PACKING} = true ]; then
    packing_options=" \
        --reset-position-ids \
        --no-create-attention-mask-in-dataloader \
    "
else
    packing_options=""
fi

if [ ${USE_SWA} = true ]; then
    WINDOW_SIZE=$((SEQ_LEN / 8))
    swa_options=" \
        --window-size ${WINDOW_SIZE} 0 \
    "
else
    swa_options=""
fi

if [ -z ${ASYNC_SAVE} ]; then
    ASYNC_SAVE=false
fi

if [ ${ASYNC_SAVE} = true ]; then
    async_save_options=" \
        --async-save \
        --use-dist-ckpt
    "
else
    async_save_options=""
fi


if [ $TASK = pretrain ]; then
    task_options=" \
        --train-mode pretrain "
elif [ $TASK = sft ]; then
    task_options=" \
        --train-mode finetune \
        --eod-mask-loss "
fi

# TRAIN_TOKENS=12174728086
# WARMUP_TOKENS=243494561
# TRAIN_ITERS=$(( ${TRAIN_TOKENS} / ${GLOBAL_BATCH_SIZE} / ${SEQ_LEN} ))
# LR_WARMUP_ITERS=$(( ${WARMUP_TOKENS}  / ${GLOBAL_BATCH_SIZE} / ${SEQ_LEN} ))
# LR_DECAY_ITERS=$(( ${TRAIN_TOKENS} /  ${GLOBAL_BATCH_SIZE} / ${SEQ_LEN} ))
TRAIN_ITERS=${TRAIN_ITERS:-10}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-0}
EXIT_INTERVAL=${EXIT_INTERVAL:-$TRAIN_ITERS}

PREFIX="021-MOE-${MODEL_SIZE}"
mkdir -p "${OUTPUT_BASEPATH}/checkpoint/"
mkdir -p "${OUTPUT_BASEPATH}/tf_logs/"
mkdir -p "${OUTPUT_BASEPATH}/log/"
current_time=$(date "+%Y.%m.%d-%H.%M")
NAME="${PREFIX}-tp-${TP}-pp-${PP}-ep-${EP}-gbs-${GLOBAL_BATCH_SIZE}-layers-${NUM_LAYERS}"

TENSORBOARD_DIR="${OUTPUT_BASEPATH}/tf_logs/${NAME}_${current_time}"
mkdir -p ${TENSORBOARD_DIR}
# TENSORBOARD_DIR="${OUTPUT_BASEPATH}/tf_logs"
SAVED_PRETRAIN_CHECKPOINT_PATH="${OUTPUT_BASEPATH}/checkpoint/${NAME}"
mkdir -p ${SAVED_PRETRAIN_CHECKPOINT_PATH}
echo $SAVED_PRETRAIN_CHECKPOINT_PATH

LOG_PATH_NAME="${OUTPUT_BASEPATH}/log/${NAME}_${current_time}"
mkdir -p ${LOG_PATH_NAME}
LOG_FILE=${LOG_PATH_NAME}/node_${NODE_RANK}.log

if [ $SAVE_CKPT = true ]; then
    save_ckpt_options=" \
        --save ${SAVED_PRETRAIN_CHECKPOINT_PATH} \
        --ckpt-format torch \
        "
    # find -L ${TOKENIZED_MODEL} -maxdepth 1 -type f -name "*.json" -print0 | xargs -0 cp -t ${SAVED_PRETRAIN_CHECKPOINT_PATH}
fi


if [ -z ${CPT_CONTINUE} ] || [ ${CPT_CONTINUE} = false ]; then
    cpt_continue_options="\
     --no-load-optim \
     --no-load-rng "
elif [ ${CPT_CONTINUE} = true ];  then
    cpt_continue_options="\
        --no-load-rng "
fi

CHECKPOINT_LOAD_PATH=${CHECKPOINT_LOAD_PATH:-$SAVED_PRETRAIN_CHECKPOINT_PATH}
if [ $CHECKPOINT_LOAD_PATH != none ]; then
    load_options=" \
        --load $CHECKPOINT_LOAD_PATH \
        --auto-detect-ckpt-format"
fi

megatron_options="  \
        --split 1 \
        --lr ${LR} \
        --min-lr ${MIN_LR} \
        --lr-decay-style ${LR_DECAY_STYLE} \
        --weight-decay ${WEIGHT_DECAY} \
        --adam-beta1 0.9 \
        --adam-beta2 0.95 \
        --clip-grad 1.0 \
        --init-method-std 0.006 \
        --attention-dropout 0.0 \
        --hidden-dropout 0.0 \
        --lr-warmup-iters ${LR_WARMUP_ITERS} \
        --train-iters ${TRAIN_ITERS} \
        --exit-interval ${EXIT_INTERVAL} \
        --micro-batch-size ${MICRO_BATCH_SIZE} \
        --global-batch-size ${GLOBAL_BATCH_SIZE} \
        --num-layers ${NUM_LAYERS} \
        --hidden-size ${HIDDEN_SIZE} \
        --num-attention-heads ${NUM_ATTN_HEADS} \
        --ffn-hidden-size ${INTERMEDIATE_SIZE} \
        --seq-length ${SEQ_LEN} \
        --log-interval 1 \
        --log-throughput \
        --eval-interval 10000 \
        --eval-iters 0 \
        --save-interval ${SAVE_INTERVAL} \
        --tensorboard-dir ${TENSORBOARD_DIR} \
        --tensorboard-queue-size 1 \
        --log-timers-to-tensorboard \
        --log-validation-ppl-to-tensorboard \
        --log-mfu \
        --mfu-base-value 280 \
        --tensor-model-parallel-size ${TP} \
        --pipeline-model-parallel-size ${PP} \
        --num-workers 8 \
        --tokenizer-type HuggingFaceTokenizer \
        --tokenizer-model ${TOKENIZED_MODEL} \
        --swiglu \
        --normalization RMSNorm \
        --norm-epsilon ${RMS_NORM_EPS} \
        --use-rotary-position-embeddings \
        --position-embedding-type rope \
        --max-position-embeddings ${MAX_POSITION_EMBEDDINGS} \
        --untie-embeddings-and-output-weights \
        --disable-bias-linear \
        --rotary-base ${ROPE_THETA} \
        --rotary-scaling-factor ${SCALE_FACTOR} \
        --kv-channels ${V_HEAD_DIM} \
        --multi-latent-attention \
        --vocab-size 102400 \
        --seed 42 \
        --distributed-timeout-minutes 60 \
        --qk-layernorm \
        --min-loss-scale 1.0 \
        --moe-token-dispatcher-type alltoall \
        --distributed-backend ${DIST_BACKEND} \
        --no-rope-fusion \
        --use-mcore-models \
        --initial-loss-scale 65536 \
        --attention-softmax-in-fp32 \
        --no-masked-softmax-fusion \
        --moe-router-force-load-balancing \
        --use-flash-fusion \
        --moe-grouped-gemm \
        --moe-grouped-gemm-local \
        --moe-permute-use-dense \
        --moe-permute-fusion \
        --moe-alltoall-overlap-comm \
        "

optimized_options="
        --moe-router-force-load-balancing \
        --use-flash-fusion \
        --moe-grouped-gemm \
        --moe-grouped-gemm-local \
        --moe-permute-use-dense \
        --moe-permute-fusion \
        --moe-alltoall-overlap-comm \
        --yarn-rope-fusion \
        "
        # --max-padding-length ${PAD_LEN} \
        # --moe-expert-capacity-factor 1 \
        # --context-parallel-size ${CP} \
        # --extra-vocab-size ${EXTRA_VOCAB_SIZE} \
        # --use-cpu-initialization \
        # --no-bias-dropout-fusion \

if [[ -z ${LOG_FILE} ]];then
  LOG_FILE=${LOG_DIR}/${LOG_NAME}
fi        

# run_cmd="torchrun $DISTRIBUTED_ARGS pretrain_gpt_10.py
run_cmd="torchrun $DISTRIBUTED_ARGS pretrain_deepseek_mx.py
 ${megatron_options} \
 ${pr_options} \
 ${load_options} \
 ${te_options} \
 ${activation_checkpoint_options} \
 ${do_options} \
 ${flash_options} \
 ${async_save_options} \
 ${sp_options} \
 ${moe_options} \
 ${offload_option} \
 ${comm_overlap_option} \
 ${packing_options} \
 ${data_cache_options} \
 ${swa_options} \
 ${save_ckpt_options} \
 ${dataset_type_options} \
 ${optimized_options} \
 2>&1 | tee ${LOG_FILE}
 "
# ${cpt_continue_options} \
# ${virtual_pp_options} \
# ${task_options} \
#
echo ${run_cmd}
eval ${run_cmd}
set +x

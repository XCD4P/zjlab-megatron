#!/bin/bash
set -eo pipefail

PLATFORM=${PLATFORM:-"V5000"}   #可选择V5000, W64, X10000, 
MODEL=${MODEL:-"llama2"}        #可选择llama2, llama3, 021,deepseek_v2 qwen2_5 ，qwen3, qwen2_5_vl  
MODEL_SIZE=${MODEL_SIZE:-"7B"}  #可根据不同的模型选择不同的MODEL_SIZE,7B, 13B, 70B, A4B, A21B
TASK=${TASK:-"pretrain"}        #可选择pretrain, sft
CICD=${CICD:-"false"}
if [ ${CICD} = "true" ]; then
    CONFIG_FILE="./${PLATFORM}/${MODEL}/${MODEL}_${MODEL_SIZE}_cicd.yaml"
    if [ ! -f "$CONFIG_FILE" ]; then
        echo "Error: Config file $CONFIG_FILE not found!"
        exit 1
    fi
    while IFS=':' read -r key value; do
        key=$(echo "$key" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        value=$(echo "$value" | sed 's/^[[:space:]]*//;s/[[:space:]]*$//')
        echo "Key: '$key', Value: '$value'"
        [[ -z "$key" || "$key" =~ ^# ]] && continue
        declare -g "$key=$value"
    done < <(sed 's/#.*$//' "$CONFIG_FILE" 2>/dev/null)
    echo "model size is : $MODEL_SIZE"
    sleep 20s
else
    TP=${TP:-1}
    PP=${PP:-1}
    CP=${CP:-1}
    EP=${EP:-1}
    AC=${AC:-"none"}
    PR=${PR:-"fp16"}
    DIST_BACKEND=${DIST_BACKEND:-"nccl"}
    SEQ_LEN=${SEQ_LEN:-4096}
    MICRO_BATCH_SIZE=${MICRO_BATCH_SIZE:-1}
    GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-1024}
    TRAIN_ITERS=${TRAIN_ITERS:-10}
    MP_AC_LAYERS=${MP_AC_LAYERS:-12}
    PRETRAIN_CHECKPOINT_PATH=${PRETRAIN_CHECKPOINT_PATH:-${ROOT_DIR}/../ckpt/Meta-Llama-2-7B-mcore-TP-${TP}-PP-${PP}}
    DATASET_PATH=${DATASET_PATH:-/mnt/moer-train/public/dataset/deepseekv2_datasets/mmap_deepseekv2_datasets_text_document}
    OUTPUT_DIR=${OUTPUT_DIR:-output}
    SAVE_CKPT=${SAVE_CKPT:-false}
    # learning rate
    LR=${LR:-3.2e-4}
    MIN_LR=${MIN_LR:-3.2e-05}
    # optimizer
    OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-false}
fi

# 调用对应平台目录下对应模型下的pretrain.sh脚本
# 设置环境变量
export PLATFORM \
       MODEL_SIZE \
       TP \
       PP \
       CP \
       EP \
       AC \
       PR \
       DIST_BACKEND \
       SEQ_LEN \
       MICRO_BATCH_SIZE \
       GLOBAL_BATCH_SIZE \
       TRAIN_ITERS \
       MP_AC_LAYERS \
       PRETRAIN_CHECKPOINT_PATH \
       DATASET_PATH \
       OUTPUT_DIR \
       LR \
       MIN_LR \
       SAVE_CKPT \
       OPTIMIZER_OFFLOAD

echo "after load all env model size is  : $MODEL_SIZE"
echo "dataset path is : $DATASET_PATH"
sleep 20s
# 调用对应平台目录下的pretrain.sh/sft.sh脚本
if [ ${TASK} = "pretrain" ]; then
    SCRIPT_PATH="./${PLATFORM}/${MODEL}/pretrain.sh"
elif [ ${TASK} = "sft" ]; then
    SCRIPT_PATH="./${PLATFORM}/${MODEL}/sft.sh"
fi

if [ -f "$SCRIPT_PATH" ]; then
    echo "Running $SCRIPT_PATH..."
    bash "$SCRIPT_PATH"
else
    echo "Error: Script $SCRIPT_PATH not found!"
    exit 1
fi
#!/bin/bash
set -eo pipefail

PLATFORM=${1:-${PLATFORM:-"V5000"}}   #可选择V5000, W64, X10000, 
MODEL=${2:-${MODEL:-"llama2"}}        #可选择llama2, llama3, 021,deepseek_v2 qwen2_5 ，qwen3, qwen2_5_vl  
MODEL_SIZE=${3:-${MODEL_SIZE:-"7B"}}  #可根据不同的模型选择不同的MODEL_SIZE,7B, 13B, 70B
TASK=${4:-${TASK:-"pretrain"}}        #可选择pretrain, sft
TP=${5:-${TP:-1}}
PP=${6:-${PP:-1}}
CP=${7:-${CP:-1}}
EP=${8:-${EP:-1}}
AC=${9:-${AC:-"none"}}
PR=${10:-${PR:-"bf16"}}
SEQ_LEN=${11:-${SEQ_LEN:-4096}}
MICRO_BATCH_SIZE=${12:-${MICRO_BATCH_SIZE:-1}}
GLOBAL_BATCH_SIZE=${13:-${GLOBAL_BATCH_SIZE:-1024}}
TRAIN_ITERS=${14:-${TRAIN_ITERS:-10}}
MP_AC_LAYERS=${15:-${MP_AC_LAYERS:-12}}
PRETRAIN_CHECKPOINT_PATH=${16:-${PRETRAIN_CHECKPOINT_PATH:-${ROOT_DIR}/../ckpt/Meta-Llama-2-7B-mcore-TP-${TP}-PP-${PP}}}
DATASET_PATH=${17:-${DATASET_PATH:-/mnt/x10000/002266/datasets/llama2/pile-llama_text_document}}
OUTPUT_DIR=${18:-${OUTPUT_DIR:-output}}
SAVE_CKPT=${19:-${SAVE_CKPT:-false}}
# learning rate
LR=${20:-${LR:-1e-4}}
MIN_LR=${21:-${MIN_LR:-1e-5}}
# optimizer
OPTIMIZER_OFFLOAD=${22:-${OPTIMIZER_OFFLOAD:-false}}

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
       OPTIMIZER_OFFLOAD \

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


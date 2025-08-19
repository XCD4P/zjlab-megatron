#!/bin/bash
set -eo pipefail

PLATFORM=${PLATFORM:-"V5000"}   #可选择V5000, W64, X10000, NV
MODEL=${MODEL:-"llama2"}        #可选择llama2, llama3, 021, qwen2_5 ，qwen3, qwen2_5_vl  
MODEL_SIZE=${MODEL_SIZE:-"7B"}  #可选择7B, 13B, 70B
TASK=${TASK:-"pretrain"}        #可选择pretrain, sft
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
DATASET_PATH=${DATASET_PATH:-/mnt/x10000/002266/datasets/llama2/pile-llama_text_document}
OUTPUT_DIR=${OUTPUT_DIR:-output}
SAVE_CKPT=${SAVE_CKPT:-false}
# learning rate
LR=${LR:-1e-4}
MIN_LR=${MIN_LR:-1e-5}
# WARMUP_ITERS=${WARMUP_ITERS:-"100"}
# LR_DECAY_ITERS=${LR_DECAY_ITERS:-"1000"}
# LR_DECAY_STYLE=${LR_DECAY_STYLE:-"cosine"}
# LR_DECAY_RATE=${LR_DECAY_RATE:-"0.1"}
# LR_DECAY_EPOCH=${LR_DECAY_EPOCH:-"10"}
# optimizer
# OPTIMIZER=${OPTIMIZER:-"adamw"}
# 调用对应平台目录下对应模型下的pretrain.sh脚本
# 设置环境变量
export PLATFORM \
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
       SAVE_CKPT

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


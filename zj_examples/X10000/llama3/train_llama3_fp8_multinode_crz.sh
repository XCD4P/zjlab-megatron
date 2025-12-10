#!/bin/bash

#!/bin/bash

# 默认参数
# DATA_FORMAT="bf16"  # 默认使用 bf16 (Llama3目前不支持切换，保留参数)
# DATASET_DIR=""      # 必须参数

# # 解析命令行参数
# while [[ $# -gt 0 ]]; do
#     case "$1" in
#         --data_format)
#             DATA_FORMAT="$2"
#             shift 2
#             ;;
#         --dataset_dir)
#             DATASET_DIR="$2"
#             shift 2
#             ;;
#         *)
#             echo "Unknown option: $1"
#             exit 1
#             ;;
#     esac
# done

export MCCL_IB_QPS_PER_CONNECTION=16
export MCCL_CROSS_NIC=0
export MCCL_IB_TC=136
export GLOO_SOCKET_IFNAME=bond0

sleep $(( RANDOM % 61 ))

DATASET_DIR=/mnt/moer-train/public/dataset/dataset
DATA_FORMAT=fp8
# 检查必要参数
if [[ -z "$DATASET_DIR" ]]; then
    echo "Error: --dataset_dir is required"
    exit 1
fi

# 生成唯一实验ID
CURRENT_TIME=$(date "+%Y%m%d_%H%M")
OUTPUT_FOLDER="${OUTPUT_DIR}/$CURRENT_TIME"
mkdir -p "${OUTPUT_FOLDER}"

# 训练配置 (使用Llama3 8B的并行参数)
TP_SIZE=1
PP_SIZE=2
EP_SIZE=1
# WORLD_SIZE=8
MICRO_BATCH_SIZE=1
# NUM_MICROBATCHES=512
# (( DP_SIZE = WORLD_SIZE / (TP_SIZE * PP_SIZE) ))
# (( GLOBAL_BATCH_SIZE = MICRO_BATCH_SIZE * NUM_MICROBATCHES * DP_SIZE ))
GLOBAL_BATCH_SIZE=${GLOBAL_BATCH_SIZE:-1024}
# 生成hostfile (单机使用本地IP)
# ip a | grep -oP 'inet \K[\d.]+' | grep -v '^127\.' | head -1 > hostfile

# NODE_ADDR=$(ip a|grep inet|grep -v 127.0.0.1|grep -v inet6|awk '{print $2;}'|tr -d "addr:"|head -n1 | cut -d '/' -f1)

# 设置环境变量
WORK_HOME="$PWD"
PATCH_HOME="$PWD/../.."
EXPNAME="tp${TP_SIZE}_pp${PP_SIZE}_mbs${MICRO_BATCH_SIZE}_gbs${GLOBAL_BATCH_SIZE}_gpus${WORLD_SIZE}_${DATA_FORMAT}_rank${RANK}"
DATA_PATH="${DATASET_DIR}/llama3-datasets/wudao_llama3bpe_content_document"
# HOSTFILE="./hostfile"
LOG_FILE="${OUTPUT_FOLDER}/$EXPNAME.log"
TOKENIZED_MODEL="${DATASET_DIR}/llama3_tokenizer"
SCRIPT_FILE="./8B/run_pretrain_llama3_musa_fp8.sh"
RDZV_ID="$CURRENT_TIME"

# 精度相关配置 
if [[ "$DATA_FORMAT" == "bf16" ]]; then
    # 移除FP8参数
    sed -i '/--fp8-format hybrid/d; /--fp8-param-gather/d' "$SCRIPT_FILE"
fi

# 运行训练
# cmd="bash -c 'cd $WORK_HOME && \
#      bash $SCRIPT_FILE $WORK_HOME $PATCH_HOME $EXPNAME $HOSTFILE \"$DATA_PATH\" \
#      $TP_SIZE $PP_SIZE \
#      $MICRO_BATCH_SIZE $GLOBAL_BATCH_SIZE $TOKENIZED_MODEL $RDZV_ID'"

# echo "=== Training Configuration ==="
# echo "Dataset dir: $DATASET_DIR"
# echo "Data format: $DATA_FORMAT (Llama3 currently only supports BF16)"
# echo "Hostfile: $(cat hostfile)"
# echo "Global batch size: $GLOBAL_BATCH_SIZE"
# echo "Log file: $LOG_FILE"
# echo "Command:"
# echo "$cmd"

# # 同时输出到标准输出和日志文件
# {
#     echo "=== Training Started at: $(date) ==="
#     echo "Command: $cmd"
#     echo "=== Training Output ==="
#     eval "$cmd"
#     echo "=== Training Finished at: $(date) ==="
# } 2>&1 | tee "$LOG_FILE"

# echo "Training completed. Log saved to: $LOG_FILE"


# set -u
#   WORK_HOME=$1
#   PATCH_HOME=$2
#   EXPNAME=$3
#   HOSTFILE=$4
#   DATA_DIR=$5
#   TP_SIZE=$6
#   PP_SIZE=$7
#   MICRO_BATCH_SIZE=$8
#   GLOBAL_BATCH_SIZE=${9}
#   TOKENIZED_MODEL=${10}
#   RDZV_ID=${11}
# set +u
# export ENABLE_PROFILER=1
# export PROFILER_FREQ=4
# export MUSA_LAUNCH_BLOCKING=1
export OMP_NUM_THREADS=4
export MUSA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7'
export MUSA_KERNEL_TIMEOUT=3200000
export ACCELERATOR_BACKEND="musa"
export MCCL_PROTOS=2
export MCCL_CHECK_POINTERS=0
export CUDA_DEVICE_MAX_CONNECTIONS=1

unset MLFLOW_TRACKING_URI

MEGATRON_PATH=${    }/../Megatron-LM
export PYTHONPATH=${MEGATRON_PATH}:${PATCH_HOME}:$PYTHONPATH
export PYTHONPATH=/mnt/moer-train/public/train_32B/Kuae2.1-1022/megatron-lm-musa-patch:/mnt/moer-train/public/zjlab-megatron/Megatron/Megatron-LM-X10000:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/openmpi/lib:/usr/local/musa/lib:${LD_LIBRARY_PATH}

if [ ! -d "${MEGATRON_PATH}/build" ]; then
    cd "${MEGATRON_PATH}"
    python setup.py build_ext --inplace
    cd -
fi

CHECKPOINT_PATH=$WORK_HOME/checkpoints/$EXPNAME
mkdir -p $CHECKPOINT_PATH
# DATA_PATH=$DATA_DIR


LOG_PATH=$WORK_HOME/logs/$EXPNAME
mkdir -p $LOG_PATH
cp $0 $LOG_PATH/
TB_PATH=$WORK_HOME/tboard/$EXPNAME
mkdir -p $TB_PATH
WB_PATH=$WORK_HOME/wandb/$EXPNAME
mkdir -p $WB_PATH

# export NODE_ADDR=$(ip a|grep inet|grep -v 127.0.0.1|grep -v inet6|awk '{print $2;}'|tr -d "addr:"|head -n1 | cut -d '/' -f1)
# export GPUS_PER_NODE=8
# export NUM_NODES=1 #$(cat $HOSTFILE | wc -l)
# export MASTER_ADDR=127.0.0.1 # $(head -n1 $HOSTFILE | awk '{print $1;}')
# export NODE_RANK=0 #$(awk '{ranks[$1]=(FNR-1);}END{print ranks["'$NODE_ADDR'"];}' $HOSTFILE)
# # export NODE_RANK=$(awk '{ranks[$1]=(FNR-1);}END{print ranks[$NODE_ADDR];}' $HOSTFILE)
# export MASTER_PORT=14388
# # export MUSA_LAUNCH_BLOCKING=1

NUM_NODES=${WORLD_SIZE:-1}
CURRENT_TIME=$(date "+%Y-%m-%d_%H:%M")
MASTER_ADDR=${MASTER_ADDR:-"localhost"}
MASTER_PORT=${MASTER_PORT:-"7018"}
GPUS_PER_NODE=8
RECOMPUTE_LAYERS=0
NODE_RANK=${RANK:-0}

EXIT_INTERVAL=${EXIT_INTERVAL:-20000000}


DISTRIBUTED_ARGS=(
    --nproc_per_node 8 
    --nnodes $NUM_NODES 
    --node_rank $NODE_RANK 
    --master_addr $MASTER_ADDR 
    --master_port $MASTER_PORT 
    --log_dir $WORK_HOME/output_log/$RDZV_ID/$EXPNAME
    --redirects ${LOG_REDIRECTS_LEVEL:-0}
)

MODEL_ARGS=(
    --num-layers 32
    --hidden-size 4096 
    --ffn-hidden-size 14336
    --num-attention-heads 32 
    --group-query-attention 
    --num-query-groups 8
    --seq-length 4096 
    --max-position-embeddings 4096 
    --norm-epsilon 1e-5 
    --attention-dropout 0.0 
    --hidden-dropout 0.0 
    --disable-bias-linear 
    --position-embedding-type rope 
    --no-position-embedding 
    --swiglu 
    --normalization RMSNorm
    --untie-embeddings-and-output-weights
)

# MODEL_ARGS=(
#     --num-layers 80
#     --hidden-size 8192 
#     --ffn-hidden-size 28672
#     --num-attention-heads 64 
#     --group-query-attention 
#     --num-query-groups 8
#     --seq-length 4096 
#     --max-position-embeddings 11072 
#     --norm-epsilon 1e-5 
#     --attention-dropout 0.0 
#     --hidden-dropout 0.0 
#     --disable-bias-linear 
#     --position-embedding-type rope 
#     --no-position-embedding 
#     --swiglu 
#     --normalization RMSNorm
#     --untie-embeddings-and-output-weights
# )

# 244140625 1T
TRAINING_ARGS=(
    --seed 42 
    --micro-batch-size $MICRO_BATCH_SIZE 
    --global-batch-size $GLOBAL_BATCH_SIZE  
    --train-samples 24414062 
    --init-method-std 0.008
    --use-mcore-models 
    --no-bias-dropout-fusion
    --no-bias-swiglu-fusion
    --use-distributed-optimizer 
    --use-flash-attn 
    --sequence-parallel 
    --recompute-granularity full 
    --recompute-method block 
    --recompute-num-layers 0 
    --distributed-backend nccl
)

# --no-bias-swiglu-fusion
# --no-rope-fusion
# --no-gradient-accumulation-fusion 
# --transformer-impl local transformer_engine
REGULARIZATION_ARGS=(
    --weight-decay 0.1 
    --adam-beta1 0.9 
    --adam-beta2 0.95 
    --clip-grad 1.0 
)

WARMUP_STEPS=2000
WARMUP_SAMPLES=$((WARMUP_STEPS * GLOBAL_BATCH_SIZE))

LEARNING_RATE_ARGS=(
    --lr 1.5e-5 
    --lr-decay-style cosine 
    # --lr-warmup-samples ${WARMUP_SAMPLES} 
    --min-lr 1.5e-6 
    --initial-loss-scale 65536 
    --min-loss-scale 1.0 
)

MODEL_PARALLEL_ARGS=(
	--tensor-model-parallel-size $TP_SIZE  
	--pipeline-model-parallel-size $PP_SIZE
    --decoder-last-pipeline-num-layers 14
)

MIXED_PRECISION_ARGS=(
    --bf16 
    --attention-softmax-in-fp32 
    --no-masked-softmax-fusion 
    --accumulate-allreduce-grads-in-fp32
)

DATA_ARGS="
    --data-path $DATA_PATH \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model ${TOKENIZED_MODEL} \
    --split 1
"


EVAL_AND_LOGGING_ARGS=(
    --log-interval 1
    --log-throughput
    --save-interval 200000 
    --eval-interval 1000 
    --save $CHECKPOINT_PATH 
    --load $CHECKPOINT_PATH 
    --eval-iters 0
    --tensorboard-dir $TB_PATH 
    --exit-interval $EXIT_INTERVAL
)

TRANSFORMER_ENGINE_ARGS=(
    --transformer-impl transformer_engine
    --fp8-format hybrid
    --fp8-param-gather
)

# if [ -n "${WANDB_API_KEY}" ]; then
#     EVAL_AND_LOGGING_ARGS+=(
#         --wandb-project ${WANDB_PROJECT:-"Mixtral-Finetuning"}
#         --wandb-exp-name ${WANDB_NAME:-"Mixtral_8x7B"} 
#     )
# fi

cmd="torchrun ${DISTRIBUTED_ARGS[@]} $WORK_HOME/pretrain_gpt.py \
        ${MODEL_ARGS[@]} \
        ${TRAINING_ARGS[@]} \
        ${REGULARIZATION_ARGS[@]}
        ${LEARNING_RATE_ARGS[@]} \
        ${MODEL_PARALLEL_ARGS[@]} \
        ${MIXED_PRECISION_ARGS[@]}
        ${DATA_ARGS[@]} \
        ${EVAL_AND_LOGGING_ARGS[@]} \
        ${TRANSFORMER_ENGINE_ARGS[@]} 2>&1 | tee ${LOG_FILE}
    "
echo $cmd
eval $cmd

# torchrun ${DISTRIBUTED_ARGS[@]} $WORK_HOME/pretrain_gpt.py \
#         ${MODEL_ARGS[@]} \
#         ${TRAINING_ARGS[@]} \
#         ${REGULARIZATION_ARGS[@]}
#         ${LEARNING_RATE_ARGS[@]} \
#         ${MODEL_PARALLEL_ARGS[@]} \
#         ${MIXED_PRECISION_ARGS[@]}
#         ${DATA_ARGS[@]} \
#         ${EVAL_AND_LOGGING_ARGS[@]} \
#         ${TRANSFORMER_ENGINE_ARGS[@]} 2>&1 | tee ${LOG_FILE}

# set +x

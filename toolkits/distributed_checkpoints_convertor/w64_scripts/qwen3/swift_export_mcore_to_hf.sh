export MEGATRON_LM_PATH=/workspace/Megatron-LM-0.12.0
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/mxgpu_llvm/lib:$LD_LIBRARY_PATH

HF_MODEL_PATH=${1:-/mnt/gxnbdrw-2/gxnbdrw-2/model/Qwen3-30B-A3B}
MCORE_MODEL_PATH=${2:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/qwen3-cpt/output/checkpoint/cpt_result}
OUT_HF_PATH=${3:-/mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/qwen3-cpt/output/converted_hf}
CUDA_VISIBLE_DEVICES=0 \
swift export \
    --model $HF_MODEL_PATH \
    --model_type qwen3_moe \
    --mcore_model  $MCORE_MODEL_PATH \
    --to_hf true \
    --torch_dtype bfloat16 \
    --output_dir $OUT_HF_PATH

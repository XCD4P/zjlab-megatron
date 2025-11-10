export MEGATRON_LM_PATH=/workspace/Megatron-LM-0.12.0
export MACA_PATH=/opt/maca
export LD_LIBRARY_PATH=$MACA_PATH/lib:$MACA_PATH/ompi/lib:$MACA_PATH/mxgpu_llvm/lib:$LD_LIBRARY_PATH

HF_MODEL_PATH=${1:-/mnt/gxnbdrw-2/gxnbdrw-2/model/Qwen3-30B-A3B}
OUT_MCORE_PATH=${2:-/mnt/gxnbdrw-2/gxnbdrw-2/model/Qwen3-30B-A3B-Megatron}
swift export \
    --model $HF_MODEL_PATH \
    --to_mcore true \
    --torch_dtype bfloat16 \
    --output_dir $OUT_MCORE_PATH

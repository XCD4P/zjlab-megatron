python tools/preprocess_data.py \
    --input /mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/jingdu/raw/$1 \
    --output-prefix /mnt/gxnbdrw-2/gxnbdrw-2/jianglinnan/qwen3-cpt/processed_data1/$2 \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model /mnt/gxnbdrw-2/gxnbdrw-2/model/Qwen3-30B-A3B \
    --json-keys text \
    --log-interval 1 \
    --workers 64

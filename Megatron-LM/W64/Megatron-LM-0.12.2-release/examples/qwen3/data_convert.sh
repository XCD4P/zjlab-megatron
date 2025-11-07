export PYTHONPATH="${PYTHONPATH}:../../"
TOKENIZER_PATH="/pde_ai/models/llm/Qwen/Qwen3-30B-A3B/"
python ../../tools/preprocess_data.py \
    --input /pde_ai/datasets/oscar-en-10k/oscar-en-10k.jsonl \
    --tokenizer-model ${TOKENIZER_PATH}  \
    --tokenizer-type HuggingFaceTokenizer \
    --output-prefix ./ \
    --json-keys text \
    --workers 16 \
    --log-interval 1000 \
    --append-eod
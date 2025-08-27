export MODEL_SIZE=7B
export STORAGE_PATH=${STORAGE_PATH:-/mnt/lhycpfs/lhy/}
export LOAD_DIR=${STORAGE_PATH}/model/Qwen2.5-7B
export SAVE_DIR=${STORAGE_PATH}/ckpt2
TP=1 PP=1 bash run_hf2mcore_qwen2.5.sh
TP=2 PP=1 bash run_hf2mcore_qwen2.5.sh
TP=4 PP=1 bash run_hf2mcore_qwen2.5.sh

TP=1 PP=2 bash run_hf2mcore_qwen2.5.sh
TP=1 PP=4 bash run_hf2mcore_qwen2.5.sh

TP=2 PP=2 bash run_hf2mcore_qwen2.5.sh
TP=2 PP=4 bash run_hf2mcore_qwen2.5.sh


export MODEL_SIZE=72B
export LOAD_DIR=${STORAGE_PATH}/model/Qwen2.5-72B
export SAVE_DIR=${STORAGE_PATH}/ckpt2
TP=8 PP=1 bash run_hf2mcore_qwen2.5.sh
TP=4 PP=2 bash run_hf2mcore_qwen2.5.sh
TP=4 PP=1 bash run_hf2mcore_qwen2.5.sh

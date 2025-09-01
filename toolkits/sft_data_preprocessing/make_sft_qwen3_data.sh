bash run_build_idxmap_sft_dataset.sh \
    /mnt/lhycpfs/lhy/dataset/sample_long_32k_sft/sample_long_sft_32k_48M.json \
    Qwen2Tokenizer \
    32768 \
    out/qwen3_8b_sample_long_sft_32k_pack \
    /mnt/lhycpfs/lhy/model/Qwen3-8B/ \
    true 

bash run_build_idxmap_sft_dataset.sh \
    /mnt/lhycpfs/lhy/dataset/sample_long_32k_sft/sample_long_sft_32k_48M.json \
    Qwen2Tokenizer \
    32768 \
    out/qwen3_32b_sample_long_sft_32k_pack \
    /mnt/lhycpfs/lhy/model/Qwen3-32B/ \
    true     

bash run_build_idxmap_sft_dataset.sh \
    /mnt/lhycpfs/lhy/dataset/sample_long_32k_sft/sample_long_sft_32k_48M.json \
    Qwen2Tokenizer \
    32768 \
    out/qwen3_30b_sample_long_sft_32k_pack \
    /mnt/lhycpfs/lhy/model/Qwen3-30B-A3B/ \
    true 

bash run_build_idxmap_sft_dataset.sh \
    /mnt/lhycpfs/lhy/dataset/sample_long_32k_sft/sample_long_sft_32k_48M.json \
    Qwen2Tokenizer \
    32768 \
    out/qwen3_235b_sample_long_sft_32k_pack \
    /mnt/lhycpfs/lhy/model/Qwen3-235B-A22B \
    true 

bash run_build_idxmap_sft_dataset.sh \
    /mnt/lhycpfs/lhy/dataset/sample_long_32k_sft/sample_long_sft_32k_48M.json \
    Qwen2Tokenizer \
    32768 \
    out/qwen3_32b_sample_long_sft_32k_pack \
    /mnt/lhycpfs/lhy/model/Qwen3-32B \
    true     


    #/mnt/lhycpfs/lhy/dataset/sample_long_32k_sft/qwen3_sample_32k/qwen3_30b-a3b_sample_long_32k_sft_pack \
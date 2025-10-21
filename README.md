## 介绍
Nh-megatron 致力于为各类开源大模型与 Megatron 训练加速引擎之间搭建高效桥梁，极大提升大模型分布式预训练与有监督指令微调（SFT）的易用性与灵活性。项目兼容多版本 Megatron和pai-megatron-patch，满足多样化的训练需求。目前已支持的主流大模型包括LLama、Qwen2.5、Qwen3、DeepseekV2等，持续扩展更多模型与硬件平台的适配能力。


## 该版本支持模型

- [X] QWen2.5-7B
- [X] QWen2.5-72B
- [X] QWen2.5 VL-7B
- [X] QWen3-8B
- [X] QWen3-32B
- [X] QWen3 MoE-30B
- [X] QWen3 MoE-235B
- [X] Llama3 8B
- [X] Llama3 70B

## 环境准备

```bash
docker pull 10.200.53.208/public/xmegatron:1.6.0 # 拉取镜像
bash docker_start.sh  # 创建容器，文件映射参数根据实际情况修改
```

多模态模型需要更改指定镜像：10.200.53.208/public/xmegatron:1.5.0-vl

## 训练案例

### 数据准备

#### pretrain数据

pretrain数据处理，命令路径：cd toolkits/pretrain_data_preprocessing/run_make_pretraining_dataset_megatron.sh
启动示例如下：
```
bash run_make_pretraining_dataset_megatron.sh $INPUT_DATA_PATH $TOKENIZER_TYPE $CONTENT$OUTPUT_DATA_PATH $LOAD_DIR
```
其中INPUT_DATA_PATH为待处理的数据路径，需要指定到json文件所在的文件夹这层；TOKENIZER_TYPE为指定的tokenizer类型，例如Qwen2Tokenizer；CONTENT为待处理数据的字段。例如"text"；OUTPUT_DATA_PATH为处理完成数据集存放路径；LOAD_DIR为处理依据模型的huggingface格式路径


#### sft数据

sft packing数据处理 命令路径：cd toolkits/sft_data_preprocessing/run_build_idxmap_sft_dataset.sh；

启动示例如下：
```
bash run_build_idxmap_sft_dataset.sh $INPUT_DATA_PATH $TOKENIZER_TYPE $SEQ_LEN $OUTPUT_DATA_PATH $LOAD_DIR $PACKING
```
其中INPUT_DATA_PATH为待处理的json文件路径；TOKENIZER_TYPE为指定的tokenizer类型，例如Qwen2Tokenizer；SEQ_LEN指序列长度；OUTPUT_DATA_PATH 为处理完成数据集存放路径；LOAD_DIR为处理依据模型的huggingface格式路径，该目录下tokenizer_config.json需要为相应instruct模型的配置文件；PACKING为是否开启packing的开关，开启传入true.

### 模型准备

nh-megatorn提供了HuggingFace模型和Megatron-core模型之间互转的脚本。

LLama3-70B模型HuggingFace转Megatron-core-Dense，启动命令示例如下：

```bash
cd toolkits/model_checkpoints_convertor/llama
bash hf2mcore_convertor_llama3_70b.sh
```

LLama3-70B模型Megatron-core-Dense转HuggingFace，启动命令示例如下：

```bash
cd toolkits/model_checkpoints_convertor/llama
bash mcore2hf_convertor_llama3_70b.sh
```

Qwen2.5 VL-7B模型HuggingFace转Megatron-core-Dense，启动命令示例如下：

```bash
cd toolkits/model_checkpoints_convertor/qwen
bash hf2mcore_qwen2.5_vl_convertor.sh
```

Qwen2.5 VL-7B模型Megatron-core-Dense转HuggingFace，启动命令示例如下：

```bash
cd toolkits/model_checkpoints_convertor/qwen
bash mcore2hf_qwen2.5_vl_convertor.sh
```

Qwen2.5-72B模型HuggingFace转Megatron-core-Dense，启动命令示例如下：
```bash
cd toolkits/distributed_checkpoints_convertor/scripts/qwen2_5/
TP=8 PP=1 MODEL_SIZE=72B bash run_hf2mcore_qwen2.5.sh
```

Qwen2.5-72B模型Megatron-core-Dense转HuggingFace，启动命令示例如下：
```bash
cd toolkits/distributed_checkpoints_convertor/scripts/qwen2_5/
MODEL_SIZE=72B bash run_mcore2hf_qwen2.5.sh
```

Qwen3-30B(A3B) HuggingFace转Megatron-core-Dense，启动命令示例如下：
```bash
cd toolkits/distributed_checkpoints_convertor/scripts/qwen3
bash run_8xP800.sh A3B /mnt/lhycpfs/lhy/model/Qwen3-30B-A3B \
/mnt/v5000-megatron/v5000-megatron/model/output/Qwen3-30B-A3B-TP1-PP1-mcore false true bf16 /mnt/lhycpfs/lhy/model/Qwen3-30B-A3B
```

Qwen3-30B(A3B) Megatron-core-Dense转HuggingFace，启动命令示例如下：
```bash
cd toolkits/distributed_checkpoints_convertor/scripts/qwen3
bash run_8xP800.sh A3B /mnt/v5000-megatron/v5000-megatron/model/output/Qwen3-30B-A3B-TP1-PP1-mcore \
/mnt/v5000-megatron/v5000-megatron/model/output/Qwen3-30B-A3B-TP1-PP1-mcore-hf true true bf16 /mnt/lhycpfs/lhy/model/Qwen3-30B-A3B
```

Qwen3-235B(A22B) HuggingFace转Megatron-core-Dense，启动命令示例如下(tp1pp2ep8,2机16卡)：
```bash
cd toolkits/distributed_checkpoints_convertor/scripts/qwen3
NUM_NODES=$WORLD_SIZE NODE_RANK=$RANK MASTER_ADDR=$MASTER_ADDR bash run_A22B_16xP800.sh A22B /mnt/lhycpfs/lhy/model/Qwen3-235B-A22B \
/mnt/v5000-megatron/v5000-megatron/model/output/Qwen3-235B-A22B-mcore false true bf16 /mnt/lhycpfs/lhy/model/Qwen3-235B-A22B
```

Qwen3-235B(A22B) Megatron-core-Dense转HuggingFace，启动命令示例如下(tp1pp2ep8,2机16卡)：
```bash
cd toolkits/distributed_checkpoints_convertor/scripts/qwen3
NUM_NODES=$WORLD_SIZE NODE_RANK=$RANK MASTER_ADDR=$MASTER_ADDR bash run_A22B_16xP800.sh A22B /mnt/v5000-megatron/v5000-megatron/model/output/Qwen3-235B-A22B-mcore \ 
/mnt/v5000-megatron/v5000-megatron/model/output/Qwen3-235B-A22B-mcore-hf true false bf16 /mnt/lhycpfs/lhy/model/Qwen3-235B-A22B
```

### 启动训练--支持两种方式
#### 方式1 ：使用train_LLM.sh脚本启动训练
支持在南湖调度系统中使用train_LLM.sh脚本启动训练，按需要在平台作业环境变量中添加配置平台，模型，模型大小，任务类型，TP，PP，CP，EP，AC，PR，SEQ_LEN，MICRO_BATCH_SIZE，GLOBAL_BATCH_SIZE，TRAIN_ITERS，MP_AC_LAYERS，PRETRAIN_CHECKPOINT_PATH，DATASET_PATH，OUTPUT_DIR，SAVE_CKPT，LR，MIN_LR，OPTIMIZER_OFFLOAD等参数，即可启动对应模型的pretrain或sft任务，示例如下：

平台作业启动命令示例如下：
```
cd zj_examples/V5000 &&
bash train_LLM.sh
```
#### 方式2 ：使用单独脚本启动训练
Qwen2.5-72B预训练启动脚本示例如下：
```
cd zj_examples/V5000/qwen2_5
bash xmegatron_qwen2.5_72b_pretrain.sh
```

Qwen2.5-72B SFT启动脚本示例如下：
```
cd zj_examples/V5000/qwen2_5
bash xmegatron_qwen2.5_72b_sft_tulu3.sh
```

QWen2.5 VL-7B预训练启动脚本示例如下：
```
cd zj_examples/V5000/qwen2_5
bash xmegatron_qwen2.5vl_7b_pretrain.sh
```

Qwen3-32B预训练启动脚本示例如下：
```
cd zj_examples/V5000/qwen3
bash xmegatron_qwen3_32b_cpt_32k.sh
```

Qwen3-32B SFT启动脚本示例如下：
```
cd zj_examples/V5000/qwen3
bash xmegatron_qwen3_32b_sft_32k.sh
```

QWen3 MoE-30B预训练启动脚本示例如下：
```
cd zj_examples/V5000/qwen3
bash xmegatron_qwen3_30b_moe_pretrain_32k.sh
```

QWen3 MoE-30B SFT启动脚本示例如下：
```
cd zj_examples/V5000/qwen3
bash xmegatron_qwen3_30b_moe_sft_32k.sh
```
## 其他功能支持

### 添加监控机器人

通过监控脚本启动训练，需指定监控间隔。
监控启动后，会在训练输出文件路径生成monitor和events文件夹，monitor文件夹下记录时间信息（总训练时长、有效训练时长、有效训练时间占比、模型初始化时长、保存断点总时长、回滚训练时长、故障发现时长、故障恢复时长、故障计数），events文件夹下记录事件信息（启动、运行、故障、结束）。

监控Qwen2.5-7B预训练启动脚本示例如下：
```
cd zj_examples/qwen2_5 && bash bash monitor_job_qwen25.sh 100
```

### 若一直任务超时，可以清除shared memor
```
ipcs -m | awk '$4 == 666 {print $2}' | while read shmid; do
    ipcrm -m $shmid
    echo "Deleted shared memory segment with ID: $shmid"
done  
```

### 监控和管理XPU设备
```
xpu-smi
```


# Llama2-7B 模型在zjlab-megatron的最佳实践

## Table of Contents
   * [安装](#安装)
   * [预训练数据集和模型下载](#预训练数据集和模型下载)
   * [模型训练流程](#模型训练流程)
      * [预训练](#预训练)
         * [预训练示例](#预训练示例)



## 安装

对应的镜像地址： https://alidocs.dingtalk.com/spreadsheetv2/b7moBgrEcNy4Yowl/edit?dentryKey=b7moBgrEcNy4Yowl&dd_user_keyboard=false&dd_progress=true&dt_editor_toolbar=true
根据要跑的组件，选择对应的镜像地址，然后运行下列代码克隆zjlab-megatron
```bash
git clone git@gitlab.zhejianglab.com:research-center-for-high-efficiency-computing-infrastructure/nanhu/nhllmtrain/zjlab-megatron.git
cd zjlab-megatron
```


## 预训练数据集和模型下载

llama2的预训练数据集在南湖调度系统的cpfs上，路径为：
/mnt/gxnbdrw-1/gxnbdrw-1/dataset/pile-llama
llama2 7b的模型文件路径在南湖调度系统的cpfs上，路径为：
/mnt/gxnbdrw-1/gxnbdrw-1/model/Meta-Llama-2-7B


## 模型训练流程

### 预训练
在llama2中，我们已将预训练整合到`xmegatron_llama2_7b_pretrain_klx.sh`脚本。

#### 预训练示例
使用以下命令启动对llama2-7B的继续预训练。

```bash
cd /zjlab-megatron/zj_examples/llama2
bash xmegatron_llama2_7b_pretrain_klx.sh
```

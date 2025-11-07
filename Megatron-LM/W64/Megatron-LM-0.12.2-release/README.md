<div align="center">

Megatron-LM & Megatron-Core For Metax
===========================
<h4>GPU optimized techniques for training transformer models at-scale</h4>

[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat)](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)
[![version](https://img.shields.io/badge/release-0.12.0-green)](./setup.py)
[![license](https://img.shields.io/badge/license-OpenBSD-blue)](./LICENSE)

<div align="left">

# Latest News
- **[2025/6 Announcement]** Megatron-LM & Megatron-Core For Metax has released mainly based on [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/tree/core_r0.12.0).

# 镜像获取
从开源的Habor中按照所需的os,python版本获取相应的镜像

# 特性介绍
本版本基于Megatron-LM core_r0.12.0,并支持官方Megatron-LM在该版本下面的所有特性（fp8除外）。此外，我们增加一些优化特性，使得Megatron-LM在MXMACA软件栈上发挥出更优的性能。

## 显存优化
   * [Activation-offload](./docs/features/Activation_offload.md)
   * [granular-recompute](./docs/features/Granular_recompute.md)
   * [optimizer-cpu-offload](./docs/features/Optimizer_CPU_offload.md)

## 计算加速
   * [flash-fusion融合算子库](./docs/features/Use_flash_fusion.md)
      * swiglu(bias swiglu)
      * repeat gqa
      * gelu(bias gelu)
      * bda(fused bias dropout add)
      * rope(rotary position embeding)
   * [yarn-rope-fusion](./docs/features/yarn_rope_fusion.md)
   * [vocab-parallel-embedding-fusion](./docs/features/Vocab_parallel_embedding_fusion.md)
   * 其他融合算子
      * LayerNorm
      * RMSNorm
      * Permute
      * Unpermute

## Attention优化
   * [use-flash-attn](./docs/features/Use_flash_attn.md)
   * [qkv-self-attention](./docs/features/QKV_self_attention.md)
   * [TE-flash-backend](./docs/features/TE_flash_backend.md)

## MOE优化
   * [Moe-alltoall-overlap-comm](./docs/features/Moe_alltoall_overlap_comm.md)
   * [Moe-batched-gemm](./docs/features/Moe_batched_gemm.md)
   * [Moe-grouped-gemm-3D](./docs/features/Moe_grouped_gemm_3D.md)
   * [Moe-reduce-memory](./docs/features/Moe_reduce_memory.md)
   * [Moe-adaptive-recompute](./docs/features/Moe_adaptive_recompute.md)
   * [Moe-router-fusion](./docs/features/Moe_router_fusion.md)

## 切分调度优化
   * [Zero-bubble](./docs/features/Zero_bubble.md)
   * [hierarchical-context-parallel](./docs/features/Hierarchical_context_parallel.md)
   * [unbalanced-PP](./docs/features/Unbalanced_pipeline_parallel.md)
   * [unbalanced-Recompute](./docs/features/Unbalanced_recompute_layers.md)
   * [Defer-emb-wgrad-compute](./docs/features/Defer_embedding_wgrad_compute.md)
   * [Empty-layers](./docs/features/Empty_layers.md)
   * [Async-log-allreduce](./docs/features/Async_log_allreduce.md)

## 计算通信并行优化
   * [Use-sdma-comm](./docs/features/Use_sdma_comm.md)
   * [Tp-overlap融合算子](./docs/features/Tp_overlap_fuseop.md)
   * [PP-comm-overlap](./docs/features/Pipeline_comm_overlap.md)

## Prof及显示特性
   * [MFU计算](./docs/features/MFU_calculate.md)
   * [NDtimeline](./docs/features/NDtimeline.md)
   * [nvtx](./docs/features/nvtx.md)

## 自动搜索与理论建模
   

## checkpoint特性
   * [Flash-checkpoint](./docs/features/Flash_checkpoint.md)

## 训练流程


# Model Zoo运行指南


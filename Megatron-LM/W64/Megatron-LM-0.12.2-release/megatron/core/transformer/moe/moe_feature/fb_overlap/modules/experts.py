#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from einops import rearrange
import torch
import torch.nn.functional as F
from megatron.core.fusions.fused_bias_swiglu import swiglu_apex
from megatron.core.tensor_parallel.random import CheckpointWithoutOutput
from megatron.core.transformer.moe.experts import GroupedMLP as MegatronGroupedMLP
from megatron.core.transformer.moe.experts import BatchedMLP as MegatronBatchedMLP
from megatron.core.transformer.moe.moe_feature.fb_overlap.modules.grouped_mlp_fb_overlap import gmm_with_detach, batchedgmm_with_detach
from megatron.core.jit import jit_fuser


class FbOverlapGmmExperts(MegatronGroupedMLP):
    # GMM Class for FB Overlap
    def __init__(self, *args, **kwargs):

        super(FbOverlapGmmExperts, self).__init__(*args, **kwargs)
        self.weight1.gmm_weight = True
        self.weight2.gmm_weight = True
        self.layer_number = None
        if self.config.gated_linear_unit:

            if self.config.activation_func not in (F.silu, F.gelu):
                raise ValueError("Activation function must be silu or gelu when using GroupedMLP.")

            if self.config.use_flash_fusion and self.config.activation_func == F.silu \
                and swiglu_apex is not None and self.config.bf16:
                glu = swiglu_apex
            else:
                @jit_fuser
                def glu(x):
                    x = torch.chunk(x, 2, dim=-1)
                    return self.config.activation_func(x[0]) * x[1]

            self.activation_func = glu


    def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs=None):
        is_recompute_activation = (
            self.config.recompute_granularity == 'selective'
            and "moe_act" in self.config.recompute_modules
        ) or self.config.moe_reduce_memory == 'level0'


        def act_func(fc1_output, permuted_probs):
            fc2_input = self.activation_func(fc1_output)
            if permuted_probs is not None:
                fc2_input = (fc2_input * permuted_probs.unsqueeze(-1)) \
                            .type(fc2_input.dtype)
            return fc2_input

        if permuted_local_hidden_states.nelement() != 0:

            w1 = self.weight1.view(self.num_local_experts, self.config.hidden_size, -1)
            w2 = self.weight2.view(self.num_local_experts, -1, self.config.hidden_size)
            fc1_output = gmm_with_detach(permuted_local_hidden_states, w1, self.weight1, bias=None, group_list=tokens_per_expert.to('cpu'))
            if is_recompute_activation:
                act_ckpt = CheckpointWithoutOutput()
                fc2_input = act_ckpt.checkpoint(act_func, fc1_output, permuted_probs)
            else:
                act_ckpt = None
                fc2_input = act_func(fc1_output, permuted_probs)
            fc2_output = gmm_with_detach(fc2_input, w2, self.weight2, bias=None, group_list=tokens_per_expert.to('cpu'))
        else:
            # No token is allocated for local experts.
            assert torch.count_nonzero(tokens_per_expert) == 0

            # Make sure parameters still have gradients when no tokens are routed to this set of experts.
            w1 = self.weight1.view(self.config.hidden_size, -1)
            w2 = self.weight2.view(-1, self.config.hidden_size)
            fc1_output = torch.matmul(permuted_local_hidden_states, w1)
            if is_recompute_activation:
                act_ckpt = CheckpointWithoutOutput()
                fc2_input = act_ckpt.checkpoint(act_func, fc1_output, permuted_probs)
            else:
                act_ckpt = None
                fc2_input = act_func(fc1_output, permuted_probs)
            fc2_output = torch.matmul(fc2_input, w2)

        if is_recompute_activation:
            act_ckpt.discard_output()

        return (fc2_output, act_ckpt), None


class FbOverlapBatchedGmmExperts(MegatronBatchedMLP):
    # GMM Class for FB Overlap
    def __init__(self, *args, **kwargs):

        super(FbOverlapBatchedGmmExperts, self).__init__(*args, **kwargs)
        self.weight1.gmm_weight = True
        self.weight2.gmm_weight = True
        self.layer_number = None

    def forward(self, permuted_local_hidden_states, tokens_per_expert, permuted_probs=None):
        is_recompute_activation = (
            self.config.recompute_granularity == 'selective'
            and "moe_act" in self.config.recompute_modules
        ) or self.config.moe_reduce_memory == 'level0'

        seq_len_for_all_expert, hidden_size = permuted_local_hidden_states.shape
        expert_number = len(tokens_per_expert)
        if seq_len_for_all_expert % expert_number == 0:
            same_tokens_per_expert = seq_len_for_all_expert // expert_number
            permuted_local_hidden_states_batched = permuted_local_hidden_states.view(expert_number, same_tokens_per_expert, hidden_size)
        else:
            raise ValueError(" must be divided evenly by expert_number for batched gemm") 
        
        @jit_fuser
        def act_func(fc1_output, permuted_probs):
            batch, seq, hidden = fc1_output.shape
            probs_reshaped = permuted_probs.view(batch, seq)
            probs_reshaped = probs_reshaped.unsqueeze(-1)
            fc2_input = self.activation_func(fc1_output)
            fc2_input = fc2_input * probs_reshaped.to(fc2_input.dtype)
            return fc2_input

        if permuted_local_hidden_states.nelement() != 0:
            w1 = self.weight1.clone()
            w2 = self.weight2.clone()
            fc1_output = batchedgmm_with_detach(permuted_local_hidden_states_batched, w1, self.weight1)
            if is_recompute_activation:
                act_ckpt = CheckpointWithoutOutput()
                fc2_input = act_ckpt.checkpoint(act_func, fc1_output, permuted_probs)
            else:
                act_ckpt = None
                fc2_input = act_func(fc1_output, permuted_probs)
            fc2_output = batchedgmm_with_detach(fc2_input, w2, self.weight2)
            fc2_output = fc2_output.reshape(fc2_output.shape[0]*fc2_output.shape[1], -1)
        else:
            # No token is allocated for local experts.
            assert torch.count_nonzero(tokens_per_expert) == 0

            # Make sure parameters still have gradients when no tokens are routed to this set of experts.
            w1 = self.weight1.clone()
            w2 = self.weight2.clone()
            fc1_output = torch.matmul(permuted_local_hidden_states, w1)
            if is_recompute_activation:
                act_ckpt = CheckpointWithoutOutput()
                fc2_input = act_ckpt.checkpoint(act_func, fc1_output, permuted_probs)
            else:
                act_ckpt = None
                fc2_input = act_func(fc1_output, permuted_probs)
            fc2_output = torch.matmul(fc2_input, w2)

        if is_recompute_activation:
            act_ckpt.discard_output()

        return (fc2_output, act_ckpt), None
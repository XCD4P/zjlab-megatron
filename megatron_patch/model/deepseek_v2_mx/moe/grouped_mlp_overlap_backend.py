# 2025 Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd.
# Copyright (c) 2024, Huawei Technologies.
# All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
from einops import rearrange
from megatron.training import get_args
from megatron.core import tensor_parallel
from megatron.core.parallel_state import get_expert_model_parallel_group, get_tensor_model_parallel_world_size, get_expert_tensor_parallel_world_size,get_expert_tensor_and_model_parallel_group
from megatron.core.transformer.moe.moe_utils import (permute_dense, async_all_to_all, forward_func, 
                                                    backward_func, get_gemm_backward_need_tensors,
                                                    set_all2all_experts_output,
                                                    get_ag_tp_hidden_status,
                                                    async_all_gather,
                                                    async_reduce_scatter,
                                                    set_rs_global_hidden_states_grad_with_handle,
                                                    permute)

from megatron.core.transformer.transformer_block import whether_recompute_activation, only_recompute_activation
try:
    from apex.grouped_gemm import grouped_gemm_cuda
except:
    from grouped_gemm import backend as grouped_gemm_cuda

# define gmm backend op
def _allocate_output(a, b, batch_sizes, trans_a, trans_b):
    assert not (trans_a and trans_b)
    assert batch_sizes.ndim == 1, "Expected 1d tensor for batch_sizes"
    assert a.ndim == 2, "Expected 2d tensor for 'a'"
    assert b.ndim == (2 if trans_a else 3)

    shape = (
        (batch_sizes.shape[0], a.shape[1], b.shape[1])
        if trans_a else
        (a.shape[0], (b.shape[1] if trans_b else b.shape[2]))
    )
    return torch.empty(*shape, device=a.device, dtype=a.dtype)
  
def _gmm(a, b, batch_sizes, trans_a=False, trans_b=False, c=None):
    if c is None:
        c = _allocate_output(a, b, batch_sizes, trans_a, trans_b)
    grouped_gemm_cuda.gmm(a, b, c, batch_sizes, trans_a, trans_b)
    return c

def gmm(a, b, batch_sizes, trans_a=False, trans_b=False, c=None):
    return _gmm(a, b, batch_sizes, trans_a, trans_b, c)

class GroupedMlpWithCompAndCommOverlapAll2All(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights1, weights2, batch_sizes, trans_b, config, args, moe_layer_ctx):
        original_weight1, original_weight2, activation_func, layer_number = args
        ctx.layer_number = layer_number
        ctx.trans_b = trans_b
        ctx.config = config
        moe_reduce_memory = ctx.config.moe_reduce_memory
        use_gmm = (inputs.nelement() != 0)
        ctx.use_gmm = use_gmm
        if use_gmm:
            mm1_out = _gmm(inputs, weights1, batch_sizes, trans_a=False, trans_b=trans_b)
        else:
            mm1_out = torch.matmul(inputs, weights1)

        if moe_reduce_memory != "disable":
            inputs.untyped_storage().resize_(0)

        act_out, detached_act_inputs = forward_func(activation_func, mm1_out)

        is_only_recompute_activation = only_recompute_activation(config, layer_number)
        if moe_reduce_memory == "level1" and not is_only_recompute_activation:
            mm1_out.untyped_storage().resize_(0)
        
        if use_gmm:
            mm2_out = _gmm(act_out, weights2, batch_sizes, trans_a=False, trans_b=trans_b)
        else:
            mm2_out = torch.matmul(act_out, weights2)

        if moe_reduce_memory == "level1" and not is_only_recompute_activation:
            act_out.untyped_storage().resize_(0)
            moe_layer_ctx.recompute_tensors = (inputs, mm1_out, act_out)

        is_recompute_activation = moe_reduce_memory == "level0" or whether_recompute_activation(config, layer_number) or (
                    moe_reduce_memory == "level1" and is_only_recompute_activation)

        if is_recompute_activation:
            act_out.untyped_storage().resize_(0)
            ctx.activation_func = activation_func

        if moe_reduce_memory != "level0" and not (moe_reduce_memory == "level1" and is_only_recompute_activation):
            ctx.save_for_backward(inputs, detached_act_inputs, act_out, weights1, weights2, original_weight1,
                                    original_weight2, batch_sizes)
        else:
            ctx.save_for_backward(detached_act_inputs, act_out, weights1, weights2, original_weight1, original_weight2,
                                  batch_sizes)

        return mm2_out, None

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_outs = grad_outs[0].contiguous()
        layer_number = ctx.layer_number
        moe_reduce_memory = ctx.config.moe_reduce_memory
        is_only_recompute_activation = only_recompute_activation(ctx.config, layer_number)

        if moe_reduce_memory != "level0" and not (moe_reduce_memory == "level1" and is_only_recompute_activation):
            mm1_inputs, act_inputs, mm2_inputs, weights1, weights2, original_weight1, original_weight2, batch_sizes = ctx.saved_tensors
        else:
            act_inputs, mm2_inputs, weights1, weights2, original_weight1, original_weight2, batch_sizes = ctx.saved_tensors

        trans_b = ctx.trans_b

        ((detach_input, indices, router_topk, global_input_tokens_local_experts_indices),
         permute2_input_detach, permute2_graph, output_splits, input_splits) = get_gemm_backward_need_tensors()
        # grad of mm2-dgrad of mm2
        if ctx.use_gmm:
            grad_mm2_inputs = _gmm(grad_outs, weights2, batch_sizes, trans_a=False, trans_b=not trans_b)
        else:
            grad_mm2_inputs = torch.matmul(grad_outs, weights2.t())
        act_graph = mm2_inputs

        is_recompute_activation = moe_reduce_memory == "level0" or whether_recompute_activation(ctx.config, layer_number) or (
                    moe_reduce_memory == "level1" and is_only_recompute_activation)
        if is_recompute_activation:
            activation_func = ctx.activation_func
            mm2_inputs = activation_func(act_inputs)

        # grad of mm2-wgrad of mm2
        if ctx.needs_input_grad[2]:
            if ctx.use_gmm:
                lhs, rhs = (grad_outs, mm2_inputs) if trans_b else (mm2_inputs, grad_outs)
                grad_weights2 = _gmm(lhs, rhs, batch_sizes, trans_a=True, trans_b=False)
            else:
                grad_weights2 = torch.matmul(mm2_inputs.t(), grad_outs)

        # grad of activation_func
        grad_outs.untyped_storage().resize_(0)
        mm2_inputs.untyped_storage().resize_(0)
        act_graph.backward(grad_mm2_inputs)
        grad_mm2_inputs.untyped_storage().resize_(0)
        act_inputs.untyped_storage().resize_(0)

        if moe_reduce_memory == "level0" or (moe_reduce_memory == "level1" and is_only_recompute_activation):
            def alltoall_token_permutation1(hidden_states, indices):
                hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
            
                if get_tensor_model_parallel_world_size() == get_expert_tensor_parallel_world_size() \
                            and get_tensor_model_parallel_world_size() > 1:
                    hidden_states = tensor_parallel.all_to_all_sp2hp(hidden_states)
               
                permutated_local_input_tokens, _ = permute_dense(
                    hidden_states,
                    indices,
                    moe_permute_use_fused=ctx.config.moe_permute_fusion
                )
                return permutated_local_input_tokens
            permutated_local_input_tokens = alltoall_token_permutation1(detach_input, indices)

            ep_group = get_expert_model_parallel_group()

            _, global_input_tokens, permute1_ep_all_to_all_handle = async_all_to_all(
                permutated_local_input_tokens,
                output_splits,
                input_splits,
                ep_group,
            )
        # grad of mm1-dgrad of mm1
        if ctx.needs_input_grad[0]:
            if ctx.use_gmm:
                mm1_inputs_grad = _gmm(act_inputs.grad, weights1, batch_sizes, trans_a=False, trans_b=not trans_b)
            else:
                mm1_inputs_grad = torch.matmul(act_inputs.grad, weights1.t())

        # 峰值
        backward_func(permute2_graph, mm1_inputs_grad)
        mm1_inputs_grad.untyped_storage().resize_(0)
        ep_group = get_expert_model_parallel_group()

        if moe_reduce_memory == "level0" or (moe_reduce_memory == "level1" and is_only_recompute_activation):
            permute1_ep_all_to_all_handle.wait()
            permutated_local_input_tokens.untyped_storage().resize_(0)

        _, permute1_backward_input, bw_permute1_ep_all2all_handle = async_all_to_all(
            permute2_input_detach.grad,
            input_splits,
            output_splits,
            ep_group,
            use_sdma=ctx.config.use_sdma_moe_comm,
        )

        set_all2all_experts_output((permute1_backward_input, bw_permute1_ep_all2all_handle))

        
        if moe_reduce_memory == "level0" or (moe_reduce_memory == "level1" and is_only_recompute_activation):
            if (get_tensor_model_parallel_world_size() == get_expert_tensor_parallel_world_size() and
                    get_tensor_model_parallel_world_size() > 1 and ctx.use_gmm):
                global_input_tokens, _ = permute_dense(
                    global_input_tokens, global_input_tokens_local_experts_indices, moe_permute_use_fused=ctx.config.moe_permute_fusion
                )
                mm1_inputs = tensor_parallel.all_gather_last_dim_from_tensor_parallel_region(
                    global_input_tokens
                )
            else:
                mm1_inputs, _ = permute_dense(
                    global_input_tokens, global_input_tokens_local_experts_indices, moe_permute_use_fused=ctx.config.moe_permute_fusion
                )                
            global_input_tokens.untyped_storage().resize_(0)
        

        # grad of mm1-wgrad of mm1
        mm1_weights_grad = None
        if ctx.needs_input_grad[1]:
            if ctx.use_gmm:
                lhs, rhs = (act_inputs.grad, mm1_inputs) if trans_b else (mm1_inputs, act_inputs.grad)
                mm1_weights_grad = _gmm(lhs, rhs, batch_sizes, trans_a=True, trans_b=False)
            else:
                mm1_weights_grad = torch.matmul(mm1_inputs.t(), act_inputs.grad)
        act_inputs.grad.untyped_storage().resize_(0)
        return mm1_inputs_grad, mm1_weights_grad, grad_weights2, None, None, None, None, None


def grouped_mlp_with_comp_and_comm_overlap_all2all(inputs, weights1, weights2, batch_sizes, trans_b, config, args, ctx):
    return GroupedMlpWithCompAndCommOverlapAll2All.apply(inputs, weights1, weights2, batch_sizes, trans_b, config, args, ctx)


class GroupedMlpWithCompAndCommOverlapAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weights1, weights2, batch_sizes, trans_b,config, args):
        original_weight1, original_weight2, activation_func, layer_number = args
     
        use_gmm = (inputs.nelement() != 0)
        ctx.use_gmm = use_gmm
        ctx.trans_b = trans_b
        ctx.config = config
        if use_gmm:
            #mm1_out = GMMFunction.builder.load().npu_gmm([inputs], [weights1], [], group_list.tolist(), 0,
            #                                             group_list_data_type)[0]
            mm1_out = _gmm(inputs,weights1,batch_sizes,trans_a=False,trans_b=trans_b)
        else:
            mm1_out = torch.matmul(inputs, weights1)
        inputs.untyped_storage().resize_(0)
        act_out, detached_act_inputs = forward_func(activation_func, mm1_out)
        if use_gmm:
            mm2_out = _gmm(act_out,weights2,batch_sizes,trans_a=False,trans_b=trans_b)
        else:
            mm2_out = torch.matmul(act_out, weights2)

        is_recompute_activation = whether_recompute_activation(config, layer_number)
                   
        if is_recompute_activation:
            act_out.untyped_storage().resize_(0)
            ctx.activation_func = activation_func
        ctx.layer_number = layer_number
        ctx.save_for_backward(detached_act_inputs, act_out, weights1, weights2, original_weight1, original_weight2,batch_sizes)
        return mm2_out, None

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_outs = grad_outs[0]
        layer_number = ctx.layer_number
        trans_b = ctx.trans_b
        config = ctx.config 
        act_inputs, act_graph, weights1, weights2, original_weight1, original_weight2,batch_sizes = ctx.saved_tensors
        token_unpermutation_graph, global_hidden_states_detach, local_map, reversed_local_input_permutation_mapping = get_gemm_backward_need_tensors()

        # grad of mm2
        if ctx.use_gmm:
            grad_mm2_inputs = \
                _gmm(grad_outs, weights2, batch_sizes, trans_a=False, trans_b=not trans_b)
        else:
            grad_mm2_inputs = torch.matmul(grad_outs, weights2.t())
        if whether_recompute_activation(config,layer_number):
            activation_func = ctx.activation_func
            act_out = activation_func(act_inputs)
            mm2_inputs = act_out
        else:
            mm2_inputs = act_graph
        
        if ctx.use_gmm:
            lhs, rhs = (grad_outs, mm2_inputs) if trans_b else (mm2_inputs, grad_outs)
            grad_weights2 = _gmm(lhs, rhs, batch_sizes, trans_a=True, trans_b=False)
        else:
            grad_weights2 = torch.matmul(mm2_inputs.t(), grad_outs)

        grad_outs.untyped_storage().resize_(0)
        mm2_inputs.untyped_storage().resize_(0)

        # grad of activation_func
        act_graph.backward(grad_mm2_inputs)
        grad_mm2_inputs.untyped_storage().resize_(0)
        act_inputs.untyped_storage().resize_(0)
        mm1_outs_grad = act_inputs.grad

        # re-gather mm1 forward inputs
        ag_inputs_tp = get_ag_tp_hidden_status() # local hidden status
        ag_inputs_tp = ag_inputs_tp.view(-1, ag_inputs_tp.shape[-1])
        ag_group = get_expert_tensor_and_model_parallel_group()  
        _, ag_inputs_tp_ep, ag_handle = async_all_gather(ag_inputs_tp, ag_group, use_sdma=ctx.config.use_sdma_moe_comm)
        if ctx.use_gmm:
            # grad of mm1-inputs
            mm1_inputs_grad = _gmm(act_inputs.grad, weights1, batch_sizes, trans_a=False, trans_b=not trans_b)
        else:
            mm1_inputs_grad = torch.matmul(act_inputs.grad, weights1.t())

        # token 反重排的反向
        backward_func(token_unpermutation_graph, mm1_inputs_grad)
        mm1_inputs_grad.untyped_storage().resize_(0)
        _, rs_global_hidden_states_grad, rs_handle = async_reduce_scatter(global_hidden_states_detach.grad,
                                                                          get_expert_tensor_and_model_parallel_group(),use_sdma=ctx.config.use_sdma_moe_comm,)
        rs_global_hidden_states_grad_with_handle = (rs_global_hidden_states_grad, rs_handle)
        ag_handle.wait()

        # token 重排计算
        tokens_per_expert = local_map.sum(dim=0).long().cpu()
        (mm1_inputs, _) = permute(
            ag_inputs_tp_ep, local_map,fused=config.moe_permute_fusion,num_out_tokens=tokens_per_expert.sum()
        )
     

        local_map.untyped_storage().resize_(0)
        ag_inputs_tp_ep.untyped_storage().resize_(0)

        mm1_weights_grad = None
       
        if ctx.use_gmm:
            lhs, rhs = (act_inputs.grad, mm1_inputs) if trans_b else (mm1_inputs, act_inputs.grad)
            mm1_weights_grad = _gmm(lhs, rhs, batch_sizes, trans_a=True, trans_b=False)
        else:
            mm1_weights_grad = torch.matmul(mm1_inputs.t(), act_inputs.grad)

        mm1_outs_grad.untyped_storage().resize_(0)
     

        set_rs_global_hidden_states_grad_with_handle(rs_global_hidden_states_grad_with_handle)
      
        return mm1_inputs_grad, mm1_weights_grad, grad_weights2, None, None, None, None

def grouped_mlp_with_comp_and_comm_overlap_allgather(inputs, weights1, weights2, batch_sizes, trans_b, config, args, ctx):
    return GroupedMlpWithCompAndCommOverlapAllGather.apply(inputs, weights1, weights2, batch_sizes, trans_b, config, args)

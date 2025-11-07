# 2025 Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd.
# Copyright (c) 2024, Huawei Technologies.
# 2024-2025  Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved. 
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

from einops import rearrange
import torch
from .weight_grad_store import WeightGradStore
from .grouped_gemm import _gmm

def get_gmm_weight_grad(inputs, grad_out, group_list, group_list_data_type, weight_param, weight_tensor, trans_b):
    if WeightGradStore.is_decoupleBlock:
        WeightGradStore.put(
            [inputs, group_list, group_list_data_type, trans_b],
            grad_out,
            weight_param,
            sequence_parallel=False,
            in_row=False,
        )
        # if hasattr(weight_param, 'grad_added_to_main_grad') and overlap_grad_reduce:
        #     # When overlap_grad_reduce is True, need to ensure that backward hooks
        #     # are all run on the main backprop thread to prevent deadlocks. Setup
        #     # dummy grad_weight tensor to prevent backward hooks from being run
        #     # in a background thread.
        #     shape = list(weight_tensor.shape)
        #     shape[1], shape[2] = shape[2], shape[1]
        #     weight_param.skip_grad_accum = True
            
        grad_weights = None
    else:
        grad_weights = _gmm(inputs.t(), grad_out, group_list, trans_a=True, trans_b=False)
    return grad_weights

class GroupedMatmulWithWeightGradDetach(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight_tensor, weight_param, group_list, in_row=False, trans_b=False):

        mm_out = _gmm(inputs, weight_tensor, group_list, trans_a=False, trans_b=trans_b)
        ctx.save_for_backward(inputs.clone(), weight_tensor, group_list)
        ctx.weight_param = weight_param
        ctx.in_row = in_row
        ctx.trans_b = trans_b
        return mm_out

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_out = grad_outs[0].contiguous()
        inputs, weight_tensor, group_list = ctx.saved_tensors
        weight_param = ctx.weight_param
        trans_b = ctx.trans_b
        # weight_tensor = rearrange(weight_tensor, 'n h f -> n f h').contiguous()

        #dgrad
        grad_inputs = None
        grad_inputs = _gmm(grad_out, weight_tensor,  group_list, trans_a=False, trans_b=not trans_b)

        #wgrad
        grad_weights = None
        grad_weights = get_gmm_weight_grad(inputs, grad_out, group_list, 0, weight_param,
                                           weight_tensor, trans_b)
        return grad_inputs, grad_weights, None, None, None

def gmm_with_detach(inputs, weight_tensor, weight_param, bias=None, group_list=None, trans_b = False):
    return GroupedMatmulWithWeightGradDetach.apply(inputs, weight_tensor, weight_param, group_list, trans_b)

def get_batchedgmm_weight_grad(inputs, grad_out, weight_param, weight_tensor):
    if WeightGradStore.is_decoupleBlock:
        WeightGradStore.put_batched(
            inputs,
            grad_out,
            weight_param,
            sequence_parallel=False,
        )

        grad_weights = None
    else:
        grad_weights = torch.matmul(inputs.t(), grad_out)
    return grad_weights

class BatchedMatmulWithWeightGradDetach(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, weight_tensor, weight_param):

        mm_out = torch.matmul(inputs, weight_tensor)
        ctx.save_for_backward(inputs.clone(), weight_tensor)
        ctx.weight_param = weight_param
        return mm_out

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_out = grad_outs[0].contiguous()
        inputs, weight_tensor = ctx.saved_tensors
        weight_param = ctx.weight_param

        # Dgrad
        grad_inputs = None
        grad_inputs = torch.matmul(grad_out, weight_tensor.permute(0, 2, 1))
        # Wgrad
        grad_weights = None
        grad_weights = get_batchedgmm_weight_grad(inputs, grad_out, weight_param, weight_tensor)

        return grad_inputs, grad_weights, None

def batchedgmm_with_detach(inputs, weight_tensor, weight_param):
    return BatchedMatmulWithWeightGradDetach.apply(inputs, weight_tensor, weight_param)
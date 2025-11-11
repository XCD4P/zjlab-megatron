# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import torch
import torch.distributed
from megatron.core.utils import prepare_input_tensors_for_wgrad_compute
from megatron.core.parallel_state import (
    get_global_memory_buffer,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_world_size,
)
from .weight_grad_store import WeightGradStore

_grad_accum_fusion_available = True
try:
    import fused_weight_gradient_mlp_cuda
except ImportError:
    _grad_accum_fusion_available = False


def linear_backward_wgrad_detach(ctx, grad_output):
    input_, weight = ctx.saved_tensors
    use_bias = ctx.use_bias
    grad_output_buffer = ctx.grad_output_buffer
    wgrad_deferral_limit = ctx.wgrad_deferral_limit

    wgrad_compute = True
    if grad_output_buffer is not None:
        if wgrad_deferral_limit == 0 or len(grad_output_buffer) < wgrad_deferral_limit:
            grad_output_buffer.append(grad_output)
            wgrad_compute = False

    if wgrad_compute:
        if ctx.sequence_parallel and not WeightGradStore.is_decoupleBlock:
            world_size = get_tensor_model_parallel_world_size()
            dim_size = list(input_.size())
            dim_size[0] = dim_size[0] * world_size

            all_gather_buffer = get_global_memory_buffer().get_tensor(
                dim_size, input_.dtype, "mpu"
            )
            handle = torch.distributed._all_gather_base(
                all_gather_buffer, input_, group=get_tensor_model_parallel_group(), async_op=True
            )

            # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
            # gather is scheduled before the input gradient computation
            total_input = all_gather_buffer
        else:
            total_input = input_
    grad_input = grad_output.matmul(weight)

    if ctx.sequence_parallel and wgrad_compute and not WeightGradStore.is_decoupleBlock:
        handle.wait()

    if wgrad_compute and not WeightGradStore.is_decoupleBlock:
        grad_output, total_input = prepare_input_tensors_for_wgrad_compute(
            grad_output, total_input
        )

    if ctx.allreduce_dgrad:
        # Asynchronous all-reduce
        handle = torch.distributed.all_reduce(
            grad_input, group=get_tensor_model_parallel_group(), async_op=True
        )
        # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
        # all-reduce is scheduled before the weight gradient computation

    if ctx.sequence_parallel:
        assert not ctx.allreduce_dgrad
        dim_size = list(input_.size())
        sub_grad_input = torch.empty(
            dim_size, dtype=input_.dtype, device=torch.cuda.current_device(), requires_grad=False
        )
        # reduce_scatter
        handle = torch.distributed._reduce_scatter_base(
            sub_grad_input, grad_input, group=get_tensor_model_parallel_group(), async_op=True
        )
        # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
        # reduce scatter is scheduled before the weight gradient computation


    if WeightGradStore.is_decoupleBlock:
        # TODO: remove clone under MLA setting
        if WeightGradStore.is_batchedgemm:
            WeightGradStore.put_batched(
                total_input.clone().detach(),
                grad_output.clone().detach(),
                weight,
                ctx.sequence_parallel,
            )
        else:
            WeightGradStore.put(
                total_input.clone().detach(),
                grad_output.clone().detach(),
                weight,
                ctx.sequence_parallel,
                in_row=not ctx.sequence_parallel
            )
        # if hasattr(weight, 'grad_added_to_main_grad') and overlap_grad_reduce:  #dualpipev not support overlap_grad_reduce now
        #     weight.skip_grad_accum = True
        grad_weight = None
    else:
        grad_weight = grad_output.t().matmul(total_input)

    grad_bias = grad_output.sum(dim=0) if use_bias else None

    if ctx.sequence_parallel:
        handle.wait()
        # Need to return None's as gradient has to flow for all the input arguments
        # provided during forward
        return sub_grad_input, grad_weight, grad_bias, None, None, None, None, None, None, None, None, None, None

    if ctx.allreduce_dgrad:
        handle.wait()

    return grad_input, grad_weight, grad_bias, None, None, None, None, None, None, None, None, None, None

#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import queue
import torch

from megatron.core.parallel_state import (
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_world_size
)
from .grouped_gemm import _gmm

def gather(input_slice, stream):
    world_size = get_tensor_model_parallel_world_size()
    dim_size = list(input_slice.size())
    dim_size[0] = dim_size[0] * world_size

    all_gather_buffer = torch.empty(
        dim_size, dtype=input_slice.dtype, device=torch.cuda.current_device(), requires_grad=False
    )
    handle = None
    forward_event = torch.cuda.Event()
    forward_event.record()
    with torch.no_grad():
        with torch.cuda.stream(stream):
            stream.wait_event(forward_event)
            handle = torch.distributed._all_gather_base(
                all_gather_buffer, input_slice, group=get_tensor_model_parallel_group(), async_op=True
            )

    # Here we rely on CUDA_DEVICE_MAX_CONNECTIONS=1 to ensure that the
    # gather is scheduled before the input gradient computation
    return all_gather_buffer, handle


class WeightGradStore:
    cache = []
    weight_grad_queue = queue.Queue()
    store_grad_cache = []
    grad_store = []
    gather_stream = None
    is_decoupleBlock = False
    is_batchedgemm = False

    @classmethod
    def set_batchedgemm(cls):
        cls.is_batchedgemm = True


    @classmethod
    def put(cls, total_input, grad_output, weight, sequence_parallel, in_row=False):
        cls.cache.append((total_input, grad_output, weight, sequence_parallel, in_row))

    @classmethod
    def flush_chunk_grad(cls):
        cls.weight_grad_queue.put(cls.cache)
        cls.cache = []

    @classmethod
    def start_decouple(cls):
        cls.is_decoupleBlock = True

    @classmethod
    def end_decouple(cls):
        cls.is_decoupleBlock = False

    @classmethod
    def overlap_all_gather(cls):
        # used for grad_output all gather in RowParallel and input all gather in ColumnParallel.
        if len(cls.cache) > 0:
            [input_, grad_output_slice, weight, sequence_parallel, in_row] = cls.cache.pop(0)
            if not sequence_parallel:
                return (input_, grad_output_slice, weight, sequence_parallel, in_row), None
            if not in_row:
                total_input, handle = gather(input_, cls.gather_stream)
                grad_output = grad_output_slice
            else:
                grad_output, handle = gather(grad_output_slice, cls.gather_stream)
                total_input = input_
            return [total_input, grad_output, weight, sequence_parallel, in_row], handle
        else:
            raise Exception("All Gather empty queue.")

    @classmethod
    def overlap_matmul(cls, grad_store_cache):
        total_input, grad_output, weight, sequence_parallel, in_row = grad_store_cache
        if hasattr(weight, 'gmm_weight'):
            inputs, group_list, group_list_data_type, trans_b = total_input
            lhs, rhs = (grad_output, inputs) if trans_b else (inputs, grad_output)                
            grad_weight = _gmm(lhs, rhs, group_list, trans_a=True, trans_b=False)
            weight.main_grad.data.add_(grad_weight.view(-1, weight.shape[-1]))
            inputs.untyped_storage().resize_(0)
            grad_output.untyped_storage().resize_(0)
        else:
            if len(grad_output.shape) > 2:
                grad_output = grad_output.contiguous()
                sb = grad_output.shape[0] * grad_output.shape[1]
                # Convert the tensor shapes to 2D for execution compatibility
                grad_output = grad_output.view(
                    sb, grad_output.shape[2]
                )
                total_input = total_input.view(
                    sb, total_input.shape[2]
                )
            grad_weight = grad_output.t().matmul(total_input)
            weight.main_grad.data.add_(grad_weight)
            total_input.untyped_storage().resize_(0)
            grad_output.untyped_storage().resize_(0)

    @classmethod
    def pop(cls, experts_only=False):
        if len(cls.cache) == 0:
            return
        
        if experts_only:
            cache_mm, cache_gmm = [], []
            for cache in cls.cache:
                if hasattr(cache[2], 'gmm_weight'):
                    cache_gmm.append(cache)
                else:
                    cache_mm.append(cache)
            if len(cache_gmm) == 0:
                return
            cls.cache = cache_gmm

        if cls.gather_stream is None:
            cls.gather_stream = torch.cuda.Stream(device=torch.cuda.current_device())

        (input_, grad_output_slice, weight, sequence_parallel, in_row), handle = cls.overlap_all_gather()
        if not sequence_parallel:
            grad_output = grad_output_slice
        else:
            grad_output, handle = gather(grad_output_slice, cls.gather_stream)
        grad_output = grad_output_slice
        cls.store_grad_cache = (input_, grad_output, weight, sequence_parallel, in_row)
        while len(cls.cache) > 0:
            if handle is not None:
                handle.wait()
            next_grad_cache, handle = cls.overlap_all_gather()
            cls.overlap_matmul(cls.store_grad_cache)
            cls.store_grad_cache = next_grad_cache
        if handle is not None:
            handle.wait()
        cls.overlap_matmul(cls.store_grad_cache)

        if experts_only:
            cls.cache = cache_mm

        cls.store_grad_cache = None

    @classmethod
    def pop_single(cls):
        if cls.weight_grad_queue.empty():
            return

        cache_list = cls.weight_grad_queue.get()
        assert len(cls.cache) == 0
        cls.cache = cache_list
        cls.pop()


    @classmethod
    def put_batched(cls, total_input, grad_output, weight, sequence_parallel):
        cls.cache.append((total_input, grad_output, weight, sequence_parallel))

    @classmethod
    def overlap_all_gather_batched(cls):
        # used for grad_output all gather in RowParallel and input all gather in ColumnParallel.
        if len(cls.cache) > 0:
            input_, grad_output_slice, weight, sequence_parallel = cls.cache.pop(0)
            if not sequence_parallel:
                return (input_, grad_output_slice, weight, sequence_parallel), None
            raise Exception("All Gather empty queue.")

    @classmethod
    def overlap_matmul_batched(cls, grad_store_cache):
        total_input, grad_output, weight, sequence_parallel = grad_store_cache
        if hasattr(weight, 'gmm_weight'):
            inputs = total_input
            grad_output = grad_output.permute(0,2,1)
            grad_weight = torch.matmul(grad_output, inputs)
            grad_weight = grad_weight.permute(0,2,1)
            weight.main_grad.data.add_(grad_weight)
            inputs.untyped_storage().resize_(0)
            grad_output.untyped_storage().resize_(0)
        else:
            grad_output = grad_output.contiguous()
            sb = grad_output.shape[0] * grad_output.shape[1]
            # Convert the tensor shapes to 2D for execution compatibility
            grad_output = grad_output.view(
                sb, grad_output.shape[2]
            )
            total_input = total_input.view(
                sb, total_input.shape[2]
            )
            grad_weight = grad_output.t().matmul(total_input)
            weight.main_grad.data.add_(grad_weight)
            total_input.untyped_storage().resize_(0)
            grad_output.untyped_storage().resize_(0)

    @classmethod
    def pop_batched(cls, experts_only=False):
        if len(cls.cache) == 0:
            return

        if experts_only:
            cache_mm, cache_gmm = [], []
            for cache in cls.cache:
                if hasattr(cache[2], 'gmm_weight'):
                    cache_gmm.append(cache)
                else:
                    cache_mm.append(cache)
            if len(cache_gmm) == 0:
                return
            cls.cache = cache_gmm

        if cls.gather_stream is None:
            cls.gather_stream = torch.cuda.Stream(device=torch.cuda.current_device())

        (input_, grad_output_slice, weight, sequence_parallel), handle = cls.overlap_all_gather_batched()
        if not sequence_parallel:
            grad_output = grad_output_slice
        else:
            grad_output, handle = gather(grad_output_slice, cls.gather_stream)
        grad_output = grad_output_slice
        cls.store_grad_cache = (input_, grad_output, weight, sequence_parallel)
        while len(cls.cache) > 0:
            if handle is not None:
                handle.wait()
            next_grad_cache, handle = cls.overlap_all_gather_batched()
            cls.overlap_matmul_batched(cls.store_grad_cache)
            cls.store_grad_cache = next_grad_cache
        if handle is not None:
            handle.wait()
        cls.overlap_matmul_batched(cls.store_grad_cache)

        if experts_only:
            cls.cache = cache_mm

        cls.store_grad_cache = None

    @classmethod
    def pop_single_batched(cls):
        if cls.weight_grad_queue.empty():
            return

        cache_list = cls.weight_grad_queue.get()
        assert len(cls.cache) == 0
        cls.cache = cache_list
        cls.pop_batched()
# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from megatron.core.tensor_parallel.random import CheckpointWithoutOutput


AsyncAll2All_INPUT = []
AsyncAll2All_OUTPUT = []


def set_async_alltoall_inputs(comm_fn, *args, **kwargs):
    AsyncAll2All_INPUT.append((comm_fn, args, kwargs))


def get_async_alltoall_outputs():
    return AsyncAll2All_OUTPUT.pop(0)


def launch_async_all2all():
    global AsyncAll2All_INPUT
    global AsyncAll2All_OUTPUT
    if len(AsyncAll2All_INPUT) > 0:
        comm_fn, args, kwargs = AsyncAll2All_INPUT.pop(0)
        output, a2a_handle = comm_fn(*args, **kwargs)
        AsyncAll2All_OUTPUT.append((output, a2a_handle))


def launch_async_all2all_hook(_):
    launch_async_all2all()


AsyncAllGather_INPUT = []
AsyncAllGather_OUTPUT = []


def set_async_allgather_inputs(comm_fn, *args, **kwargs):
    AsyncAllGather_INPUT.append((comm_fn, args, kwargs))


def get_async_allgather_outputs():
    return AsyncAllGather_OUTPUT.pop(0)


def launch_async_allgather():
    global AsyncAllGather_INPUT
    global AsyncAllGather_OUTPUT
    if len(AsyncAllGather_INPUT) > 0:
        comm_fn, args, kwargs = AsyncAllGather_INPUT.pop(0)
        output, allgather_handle = comm_fn(*args, **kwargs)
        AsyncAllGather_OUTPUT.append((output, allgather_handle))


def launch_async_allgather_hook(_):
    launch_async_allgather()


def attention_forward(
    self,
    hidden_states,
    residual,
    attention_mask=None,
    inference_params=None,
    rotary_pos_emb=None,
    rotary_pos_cos=None,
    rotary_pos_sin=None,
    attention_bias=None,
    packed_seq_params=None,
    dualpipev_recompute_norm=False
):
    # Optional Input Layer norm
    def pre_norm(hidden_states):
        input_layernorm_output = self.input_layernorm(hidden_states)
        return input_layernorm_output

    if dualpipev_recompute_norm:
        self.norm_ckpt1 = CheckpointWithoutOutput()
        input_layernorm_output = self.norm_ckpt1.checkpoint(pre_norm, hidden_states)
    else:
        input_layernorm_output = pre_norm(hidden_states)

    # Self attention.
    attention_output_with_bias = self.self_attention(
        input_layernorm_output,
        attention_mask=attention_mask,
        inference_params=inference_params,
        rotary_pos_emb=rotary_pos_emb,
        rotary_pos_cos=rotary_pos_cos,
        rotary_pos_sin=rotary_pos_sin,
        attention_bias=attention_bias,
        packed_seq_params=packed_seq_params,
    )

    # TODO: could we move `bias_dropout_add_exec_handler` itself
    # inside the module provided in the `bias_dropout_add_spec` module?
    with self.bias_dropout_add_exec_handler():
        hidden_states = self.self_attn_bda(self.training, self.config.bias_dropout_fusion)(
            attention_output_with_bias, residual, self.hidden_dropout
        )

    if dualpipev_recompute_norm:
        self.norm_ckpt1.discard_output()
        hidden_states.register_hook(self.norm_ckpt1._recompute)

    return hidden_states

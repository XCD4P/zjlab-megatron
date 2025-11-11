# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Union

import torch

from megatron.core import parallel_state, tensor_parallel
from megatron.core.transformer.mlp import MLPSubmodules, MLP
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.moe.legacy_a2a_token_dispatcher import (  # type: ignore
    MoEAlltoAllSEQTokenDispatcher,
)
from megatron.core.transformer.moe.router import TopKRouter
from megatron.core.transformer.moe.router_patch import TopKRouter as TopKRouterFuse
from megatron.core.transformer.moe.token_dispatcher import (
    MoEAllGatherTokenDispatcher,
    MoEAlltoAllTokenDispatcher,
    MoEFlexTokenDispatcher,
    MoETokenDispatcher,
    MoEAlltoAllOverlapTokenDispatcher,
)
from megatron.core.transformer.spec_utils import ModuleSpec, build_module
from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class MoESubmodules:
    """MoE Layer Submodule spec"""

    experts: Union[ModuleSpec, type] = None
    shared_experts: Union[ModuleSpec, type] = None


class BaseMoELayer(MegatronModule, ABC):
    """Base class for a mixture of experts layer.

    Args:
        config (TransformerConfig): Configuration object for the transformer model.
    """

    def __init__(self, config: TransformerConfig, layer_number: Optional[int] = None):
        super(BaseMoELayer, self).__init__(config)
        self.config = config
        self.expert_parallel_size = parallel_state.get_expert_model_parallel_world_size()
        assert self.expert_parallel_size > 0, "Expected non-negative expert parallel size"

        assert self.config.num_moe_experts % self.expert_parallel_size == 0
        self.num_local_experts = self.config.num_moe_experts // self.expert_parallel_size
        local_expert_indices_offset = (
            parallel_state.get_expert_model_parallel_rank() * self.num_local_experts
        )

        self.use_shared_expert = self.config.moe_shared_expert_intermediate_size is not None
        self.shared_expert_overlap = self.config.moe_shared_expert_overlap

        self.local_expert_indices = [
            local_expert_indices_offset + i for i in range(self.num_local_experts)
        ]
        assert all(map(lambda x: x < self.config.num_moe_experts, self.local_expert_indices))
        self.router: Union[TopKRouter, TopKRouterFuse, None] = None
        self.experts = None
        self.shared_experts = None
        self.token_dispatcher: Optional[MoETokenDispatcher] = None
        self.layer_number = layer_number

    @abstractmethod
    def forward(self, hidden_states):
        """Forward method for the MoE layer."""
        pass

    def set_layer_number(self, layer_number: int):
        """Set the layer number for the MoE layer."""
        self.layer_number = layer_number
        self.router.set_layer_number(layer_number)
        self.experts.set_layer_number(layer_number)


class MoELayer(BaseMoELayer):
    """Mixture of Experts layer.

    This layer implements a Mixture of Experts model, where each token is routed to a
    subset of experts. This implementation supports different token dispatching
    strategies such as All-to-All and All-Gather.
    """

    def __init__(
        self,
        config: TransformerConfig,
        submodules: Optional[MoESubmodules] = None,
        layer_number: Optional[int] = None,
    ):
        self.submodules = submodules
        super(MoELayer, self).__init__(config=config, layer_number=layer_number)
        self.moe_layer_recompute = (
            config.recompute_granularity == 'selective' and "moe" in config.recompute_modules
        )

        # Initialize router
        if self.config.moe_router_fusion:
            self.router = TopKRouterFuse(config=self.config)
        else:
            self.router = TopKRouter(config=self.config)

        # Initialize token dispatcher
        if config.moe_token_dispatcher_type == "allgather":
            self.token_dispatcher = MoEAllGatherTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        elif config.moe_token_dispatcher_type == "alltoall":
            if not config.moe_alltoall_overlap_comm:
                self.token_dispatcher = MoEAlltoAllTokenDispatcher(
                    self.num_local_experts, self.local_expert_indices, config=self.config
                )
            else:
                self.token_dispatcher = MoEAlltoAllOverlapTokenDispatcher(
                    self.num_local_experts, self.local_expert_indices, config=self.config
                )                
        elif config.moe_token_dispatcher_type == "alltoall_seq":
            self.token_dispatcher = MoEAlltoAllSEQTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        elif config.moe_token_dispatcher_type == "flex":
            self.token_dispatcher = MoEFlexTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        else:
            raise ValueError(
                f"Unsupported token dispatcher type: {config.moe_token_dispatcher_type}"
            )

        # Initialize experts
        self.experts = build_module(self.submodules.experts, self.num_local_experts, self.config)

        self.adaptive_recompute = False
        self.original_moe_reduce_memory = config.moe_reduce_memory
        self.original_moe_reduce_memory_num_layers = config.moe_reduce_memory_num_layers
        self.original_moe_reduce_memory_num_layers_list = config.moe_reduce_memory_num_layers_list

        # Initialize shared experts
        if self.use_shared_expert:
            if not self.config.moe_alltoall_overlap_comm:
                self.shared_experts = build_module(self.submodules.shared_experts, config=self.config)
                if self.shared_expert_overlap:
                    self.token_dispatcher.set_shared_experts(self.shared_experts)
            else:
                from megatron.core.transformer.moe.layers import ColumnParallelLinear, RowParallelLinear
                self.shared_experts = MLP(config, MLPSubmodules(linear_fc1=ColumnParallelLinear,
                                                linear_fc2=RowParallelLinear,), shared_expert=True)
                
    def moe_adaptive_recompute(self):
        tp_size = parallel_state.get_tensor_model_parallel_world_size()
        etp_size = parallel_state.get_expert_tensor_parallel_world_size()
        ep_size = parallel_state.get_expert_model_parallel_world_size()
        cp_size = parallel_state.get_context_parallel_world_size()
        if ep_size == 1:
            return False
        average_tokens = self.config.seq_length * self.config.moe_router_topk  / self.config.num_moe_experts
        average_tokens_per_expert = average_tokens / cp_size * ep_size / (tp_size / etp_size)
        if self.token_dispatcher.num_global_tokens_per_expert is not None:
            shape = self.token_dispatcher.num_global_tokens_per_expert.shape
            if len(shape) == 3:
                total_tokens_per_ep_rank = self.token_dispatcher.num_global_tokens_per_expert.view(shape[0], shape[1], self.num_local_experts, ep_size).sum(dim=(0, 1, 2))
            elif len(shape) == 2:
                total_tokens_per_ep_rank = self.token_dispatcher.num_global_tokens_per_expert.view(shape[0], self.num_local_experts, ep_size).sum(dim=(0, 1))
            else:
                pass
            if max(total_tokens_per_ep_rank) > average_tokens_per_expert * self.num_local_experts * self.config.moe_adaptive_recompute_scale:
                #print(max(total_tokens_per_ep_rank), average_tokens_per_expert * self.num_local_experts)
                return True
        return False

    def forward_ori(self, hidden_states: torch.Tensor):
        """Forward pass for the MoE layer.

        The forward pass comprises four main steps:
        1. Routing & Preprocessing: Route tokens to the assigned experts and prepare for dispatch.
        2. Dispatch: Tokens are sent to the expert devices using communication collectives.
        3. Expert Computation: Experts process the dispatched tokens.
        4. Combine: The outputs from the experts are combined and returned.

        Args:
            hidden_states (torch.Tensor): The input tensor to the MoE layer.

        Returns:
            A tuple containing the output tensor and the MLP bias, if any.
        """
        if (
            self.training
            and self.config.tensor_model_parallel_size > 1
            and not self.config.sequence_parallel
        ):
            raise ValueError(
                "During training, performance may degrade if MoE and tensor parallelism"
                "are enabled without also enabling sequence parallelism."
            )

        # MoE forward: route -> dispatch -> compute -> combine
        def custom_forward(hidden_states):
            hidden_states, probs, residual = self.router_and_preprocess(hidden_states)
            dispatched_input, probs = self.dispatch(hidden_states, probs)
            output, shared_expert_output, mlp_bias = self.experts_compute(
                dispatched_input, probs, residual
            )
            output = self.combine(output, shared_expert_output)
            return output, mlp_bias
        if self.config.moe_adaptive_recompute and self.moe_adaptive_recompute():
            self.adaptive_recompute = True
        else:
            self.adaptive_recompute = False

        if self.moe_layer_recompute or self.adaptive_recompute:
            output, mlp_bias = tensor_parallel.checkpoint(custom_forward, False, hidden_states)
        else:
            output, mlp_bias = custom_forward(hidden_states)

        return output, mlp_bias

    def forward_overlap_alltoall(self, hidden_states: torch.Tensor):
        from megatron.core.transformer.moe.moe_layer_overlap import MoELayerOverlapAll2All
        if self.config.moe_adaptive_recompute:
            if self.moe_adaptive_recompute():
                pp_size = parallel_state.get_pipeline_model_parallel_world_size()
                layer_per_chunk = (self.config.num_layers + pp_size - 1) // pp_size
                self.config.moe_reduce_memory = "level1"
                self.config.moe_reduce_memory_num_layers = layer_per_chunk
                self.config.moe_reduce_memory_num_layers_list = None
            else:
                self.config.moe_reduce_memory = self.original_moe_reduce_memory
                self.config.moe_reduce_memory_num_layers = self.original_moe_reduce_memory_num_layers
                self.config.moe_reduce_memory_num_layers_list = self.original_moe_reduce_memory_num_layers_list
            self.experts.config = self.config
            if self.shared_experts is not None:
                self.shared_experts.config = self.config
        if self.shared_experts is not None: 
            self.shared_experts.set_layer_number(self.layer_number)
        return MoELayerOverlapAll2All.apply(hidden_states, self)

    def forward(self, hidden_states: torch.Tensor):
        if self.config.moe_alltoall_overlap_comm:
            return self.forward_overlap_alltoall(hidden_states)
        else:
            return self.forward_ori(hidden_states)

    def backward_dw(self):
        """Compute weight gradients for experts and shared experts."""
        self.experts.backward_dw()
        if self.use_shared_expert and not self.shared_expert_overlap:
            self.shared_experts.backward_dw()

    def router_and_preprocess(self, hidden_states: torch.Tensor):
        """Compute and preprocess token routing for dispatch.

        This method uses the router to determine which experts to send each token to,
        producing routing probabilities and a mapping. It then preprocesses the
        hidden states and probabilities for the token dispatcher. The original
        hidden states are returned as a residual connection.
        """
        residual = hidden_states
        probs, routing_map = self.router(hidden_states)
        hidden_states, probs = self.token_dispatcher.dispatch_preprocess(
            hidden_states, routing_map, probs
        )
        return hidden_states, probs, residual

    def dispatch(self, hidden_states: torch.Tensor, probs: torch.Tensor):
        """Dispatches tokens to assigned expert ranks via communication.
        This method performs the actual communication (e.g., All-to-All) to distribute
        tokens and their associated probabilities to the devices hosting their assigned
        experts.
        """
        return self.token_dispatcher.token_dispatch(hidden_states, probs)

    def experts_compute(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, residual: torch.Tensor
    ):
        """Computes the output of the experts on the dispatched tokens.

        This method first post-processes the dispatched input to get permuted tokens
        for each expert. It then passes the tokens through the local experts.
        If a shared expert is configured and not overlapped with communication,
        it is also applied. The output from the experts is preprocessed for the
        combine step.
        """
        shared_expert_output = None
        if self.use_shared_expert and not self.shared_expert_overlap:
            # Compute the shared expert separately when not overlapped with communication.
            shared_expert_output = self.shared_experts(residual)
        dispatched_input, tokens_per_expert, permuted_probs = (
            self.token_dispatcher.dispatch_postprocess(hidden_states, probs)
        )
        expert_output, mlp_bias = self.experts(dispatched_input, tokens_per_expert, permuted_probs)
        assert mlp_bias is None, f"mlp_bias is not supported for {type(self.token_dispatcher)}"
        output = self.token_dispatcher.combine_preprocess(expert_output)

        return output, shared_expert_output, mlp_bias

    def combine(self, output: torch.Tensor, shared_expert_output: Optional[torch.Tensor]):
        """Combines expert outputs via communication and adds shared expert output.

        This method uses the token dispatcher to combine the outputs from different
        experts (e.g., via an All-to-All communication). It then adds the output
        from the shared expert if it exists.
        """
        output = self.token_dispatcher.token_combine(output)
        output = self.token_dispatcher.combine_postprocess(output)
        if shared_expert_output is not None:
            output = output + shared_expert_output
        return output
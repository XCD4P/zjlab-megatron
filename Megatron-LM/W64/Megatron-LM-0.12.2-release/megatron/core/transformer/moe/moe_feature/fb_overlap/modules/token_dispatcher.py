# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import torch
from megatron.core.tensor_parallel import gather_from_sequence_parallel_region
from megatron.core.transformer.moe.moe_utils import (
    permute,
    unpermute,
    sort_chunks_by_idxs,
)
from megatron.core.transformer import TransformerConfig
from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher, MoEAllGatherTokenDispatcher
from megatron.core.transformer.moe.comm_utils import async_all_to_all, async_all_gather, async_reduce_scatter
from typing import Dict, Tuple, List, Optional

class MOEAlltoAllFbOverlapTokenDispatcher(MoEAlltoAllTokenDispatcher):
    OVERLAP_STREAM = None

    def __init__(self, num_local_experts, local_expert_indices, config):
        """
        Initialize the AlltoAll token dispatcher.

        Args:
            num_local_experts (int): Number of local experts on the current device.
            local_expert_indices (List[int]): Indices of local experts on the current device.
            config (TransformerConfig): Configuration for the transformer model.
        """
        super(MOEAlltoAllFbOverlapTokenDispatcher, self).__init__(num_local_experts, local_expert_indices, config)
        if MOEAlltoAllFbOverlapTokenDispatcher.OVERLAP_STREAM is None:
            MOEAlltoAllFbOverlapTokenDispatcher.OVERLAP_STREAM = torch.cuda.Stream(device=torch.cuda.current_device())
        self.overlap_stream = MOEAlltoAllFbOverlapTokenDispatcher.OVERLAP_STREAM

    def preprocess(self, routing_map):
        """
        Preprocess routing map for AlltoAll communication and token permutation.
        This method computes the number of tokens assigned to each expert based on
        the routing map. It also initializes the necessary data structures for
        AlltoAll communication, such as input and output splits, and the mapping
        between global tokens and local experts.

        Args:
            routing_map (torch.Tensor): The mapping of tokens to experts, with shape
                [num_tokens, num_experts].

        Returns:
            torch.Tensor: Tensor containing the number of tokens assigned to local expert.
        """
        num_local_tokens_per_expert = routing_map.sum(dim=0).long()

        # Dropless
        self.num_out_tokens = routing_map.size(0) * self.config.moe_router_topk
        if self.ep_size > 1 or self.num_local_experts > 1:
            # Token dropless and enable ep. A synchronization is needed before expert parallel
            # AlltoAll communication to get the `input_splits` and `output_splits` CPU values.
            self.cuda_sync_point = "before_ep_alltoall"
        else:
            # Token dropless and no ep. A synchronization is needed before the returns
            # to get the `tokens_per_expert` CPU value for
            self.cuda_sync_point = "before_finish"

        if self.ep_size > 1 or self.tp_size > 1:
            # ===================================================
            # Calculate input_splits, output_splits for alltoall/allgather in variable size.
            # ===================================================
            self.input_splits = (
                num_local_tokens_per_expert.reshape(self.ep_size, self.num_local_experts)
                .sum(axis=1)
                .to(torch.device("cpu"), non_blocking=True)
                .numpy()
            )
            # Gather the global distribution of tokens across ranks.
            # num_global_tokens_per_expert represents the number of tokens sent to each
            # expert by all ranks.
            # [tp_size, ep_size, num_experts]
            num_global_tokens_per_expert = (
                gather_from_sequence_parallel_region(
                    num_local_tokens_per_expert, group=self.tp_ep_group
                )
                .reshape(self.ep_size, self.tp_size, self.num_experts)
                .transpose(0, 1)
            )
            # [tp_size, ep_size, num_experts] -> [tp_size, ep_size, num_local_experts]
            num_global_tokens_per_local_expert = num_global_tokens_per_expert[
                                                 :, :, self.local_expert_indices[0]: self.local_expert_indices[-1] + 1
                                                 ].contiguous()
            # [tp_size, ep_size, num_local_experts] -> [tp_size, ep_size]
            num_global_tokens_per_rank = num_global_tokens_per_local_expert.sum(axis=2)
            # [tp_size, ep_size] -> [ep_size]
            # self.output_splits represents the number of tokens received by the current rank
            # from other EP rank.
            self.output_splits = (
                num_global_tokens_per_rank[self.tp_rank]
                .to(torch.device("cpu"), non_blocking=True)
                .numpy()
            )
            # [tp_size, ep_size] -> [tp_size]
            # self.output_splits_tp represents the number of tokens received by the current
            # rank from other TP rank.
            self.output_splits_tp = (
                num_global_tokens_per_rank.sum(axis=1)
                .to(torch.device("cpu"), non_blocking=True)
                .numpy()
            )
            num_tokens_per_local_expert = num_global_tokens_per_local_expert.sum(dim=(0, 1))
        else:
            num_global_tokens_per_local_expert = num_local_tokens_per_expert.reshape(
                self.num_experts
            )
            num_tokens_per_local_expert = num_local_tokens_per_expert

        if self.num_local_experts > 1:
            self.num_global_tokens_per_local_expert_cpu = num_global_tokens_per_local_expert.view(
                -1, self.num_local_experts
            ).to(torch.device("cpu"), non_blocking=True)

        return num_tokens_per_local_expert



    def token_permute1(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor,
    ):
        """
        Dispatch tokens to local experts before alltoall comm

        Args:
            hidden_states (torch.Tensor): Input token embeddings.
            probs (torch.Tensor): Probs of tokens assigned to experts.
                Shape: [num_tokens, num_experts].
            routing_map (torch.Tensor): Mapping of tokens assigned to experts.
                Shape: [num_tokens, num_experts].

        Returns:
            Tuple[torch.Tensor, torch.Tensor]:
                - Permuted token embeddings for local experts.
                - Number of tokens per expert.
        """
        # Preprocess: Get the metadata for communication, permutation and computation operations.
        self.hidden_shape = hidden_states.shape
        self.probs = probs
        self.routing_map = routing_map
        assert probs.dim() == 2, "Expected 2D tensor for probs"
        assert routing_map.dim() == 2, "Expected 2D tensor for token2expert mask"
        assert routing_map.dtype == torch.bool, "Expected bool tensor for mask"
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        tokens_per_expert = self.preprocess(self.routing_map)

        # Permutation 1: input to AlltoAll input
        self.hidden_shape_before_permute = hidden_states.shape
        if self.cuda_sync_point == "before_permutation_1":
            torch.cuda.current_stream().synchronize()

        event = torch.cuda.current_stream().record_event()
        with torch.cuda.stream(self.overlap_stream):
            self.overlap_stream.wait_event(event)
            permutated_local_input_tokens, permuted_probs, self.reversed_local_input_permutation_mapping = permute(
                hidden_states, routing_map, probs=probs, num_out_tokens=self.num_out_tokens, fused=self.config.moe_permute_fusion
            )
            _ = self.reversed_local_input_permutation_mapping.sum().item() 

        return permutated_local_input_tokens, permuted_probs, tokens_per_expert


    def async_dispatch_comm(
        self, permutated_local_input_tokens, permutated_local_input_token_probs=None,
        input_splits=None, output_splits=None, output_splits_tp=None, wait_event=None
    ):
        input_splits = input_splits if input_splits is not None else self.input_splits
        output_splits = output_splits if output_splits is not None else self.output_splits
        output_splits_tp = output_splits_tp if output_splits_tp is not None else self.output_splits_tp
        _, global_input_tokens, comm_handle = async_all_to_all(
            permutated_local_input_tokens,
            output_splits,
            input_splits,
            self.ep_group,
            event=wait_event,
            stream=torch.cuda.current_stream() if wait_event else None,
            use_sdma=self.config.use_sdma_moe_comm,
        )

        global_input_token_probs, prob_comm_handle = None, None
        if permutated_local_input_token_probs is not None:
            _, global_input_token_probs, prob_comm_handle = async_all_to_all(
                permutated_local_input_token_probs,
                output_splits,
                input_splits,
                self.ep_group,
                event=comm_handle,
                stream=torch.cuda.current_stream(),
                use_sdma=self.config.use_sdma_moe_comm,
            )

        if self.tp_size > 1:
            _, global_input_tokens, comm_handle = async_all_gather(
                global_input_tokens, self.tp_group, output_split_sizes=output_splits_tp.tolist() if output_splits_tp is not None else None,
                event=prob_comm_handle if prob_comm_handle else comm_handle, stream=torch.cuda.current_stream()
            )
            if global_input_token_probs is not None:
                _, global_input_token_probs, prob_comm_handle = async_all_gather(
                    global_input_token_probs, self.tp_group, output_split_sizes=output_splits_tp.tolist() if output_splits_tp is not None else None,
                    event=prob_comm_handle, stream=torch.cuda.current_stream()
                )


        return (global_input_tokens, comm_handle), (global_input_token_probs, prob_comm_handle)


    def backward_async_dispatch_comm(
        self, tokens_grad, token_probs_grad=None,
        input_splits=None, output_splits=None, input_splits_tp=None, wait_event=None
    ):
        last_comm_handle = wait_event
        if self.tp_size > 1:
            input_split_sizes = input_splits_tp.tolist() if input_splits_tp is not None else None
            _, tokens_grad, last_comm_handle = async_reduce_scatter(
                tokens_grad, self.tp_group, input_split_sizes=input_split_sizes,
                event=wait_event, stream=torch.cuda.current_stream() if wait_event else None
            )
            if token_probs_grad is not None:
                _, token_probs_grad, last_comm_handle = async_reduce_scatter(
                    token_probs_grad, self.tp_group, input_split_sizes=input_split_sizes,
                    event=wait_event, stream=torch.cuda.current_stream() if wait_event else None
                )

        _, tokens_grad, tokens_comm_handle = async_all_to_all(
            tokens_grad, output_splits, input_splits, self.ep_group, event=last_comm_handle,
            stream=torch.cuda.current_stream() if last_comm_handle else None,use_sdma=self.config.use_sdma_moe_comm,
        )
        token_probs_comm_handle = None
        if token_probs_grad is not None:
            _, token_probs_grad, token_probs_comm_handle = async_all_to_all(
                token_probs_grad, output_splits, input_splits, self.ep_group, event=last_comm_handle,
                stream=torch.cuda.current_stream() if last_comm_handle else None,use_sdma=self.config.use_sdma_moe_comm,
            )

        return (tokens_grad, tokens_comm_handle), (token_probs_grad, token_probs_comm_handle)


    def token_permute2(self, global_input_tokens, global_input_token_probs, num_global_tokens_per_local_expert_cpu=None):
        num_global_tokens_per_local_expert_cpu = num_global_tokens_per_local_expert_cpu \
            if num_global_tokens_per_local_expert_cpu is not None else self.num_global_tokens_per_local_expert_cpu

        # Permutation 2: AlltoAll output to expert input if num_local_experts > 1
        if self.num_local_experts > 1:
            global_input_tokens, global_input_token_probs = sort_chunks_by_idxs(
                global_input_tokens,
                num_global_tokens_per_local_expert_cpu.ravel().to(global_input_tokens.device),
                self.sort_input_by_local_experts,
                probs=global_input_token_probs,
                fused=self.config.moe_permute_fusion,
            )

        if self.cuda_sync_point == "before_finish":
            torch.cuda.current_stream().synchronize()

        return global_input_tokens, global_input_token_probs


    def token_unpermute1(
        self, hidden_states: torch.Tensor, bias: torch.Tensor = None,
    ):
        """
        Reverse the token permutation to restore the original order.

        Args:
            hidden_states (torch.Tensor): Output from local experts.
            bias (torch.Tensor, optional): Bias tensor (not supported).

        Returns:
            Tuple[torch.Tensor, Optional[torch.Tensor]]:
                - Unpermuted token embeddings in the original order.
                - None (bias is not supported).
        """
        assert bias is None, "Bias is not supported in MoEAlltoAllTokenDispatcher"
        # Unpermutation 2: expert output to AlltoAll input
        # hidden_states: [SEQL, H] -> [SEQL, H/TP]
        if self.num_local_experts > 1:
            hidden_states, _ = sort_chunks_by_idxs(
                hidden_states,
                self.num_global_tokens_per_local_expert_cpu.T.ravel().to(hidden_states.device),
                self.restore_output_by_local_experts,
                fused=self.config.moe_permute_fusion,
            )

        return hidden_states


    def async_combine_comm(self, hidden_states, input_splits=None, output_splits=None, input_splits_tp=None, wait_event=None):

        # Perform expert parallel AlltoAll communication
        output_splits = output_splits if output_splits is not None else self.input_splits
        input_splits = input_splits if input_splits is not None else self.output_splits
        input_splits_tp = input_splits_tp if input_splits_tp is not None else self.output_splits_tp


        if self.tp_size > 1:
            _, hidden_states, wait_event = async_reduce_scatter(
                hidden_states, self.tp_group, input_split_sizes=input_splits_tp.tolist() if input_splits_tp is not None else None,
                event=wait_event, stream=torch.cuda.current_stream() if wait_event else None
            )

        _, permutated_local_input_tokens, comm_handle = async_all_to_all(
            hidden_states,
            output_splits,
            input_splits,
            self.ep_group,
            event=wait_event,
            stream=torch.cuda.current_stream() if wait_event else None,
            use_sdma=self.config.use_sdma_moe_comm,
        )

        return permutated_local_input_tokens, comm_handle


    def backward_async_combine_comm(self, tokens_grad, input_splits=None, output_splits=None, output_splits_tp=None, wait_event=None):

        _, tokens_grad, comm_handle = async_all_to_all(
            tokens_grad, output_splits, input_splits, self.ep_group, event=wait_event,
            stream=torch.cuda.current_stream() if wait_event else None,
            use_sdma=self.config.use_sdma_moe_comm,
        )

        if self.tp_size > 1:
            output_split_sizes = output_splits_tp.tolist() if output_splits_tp is not None else None
            _, tokens_grad, comm_handle = async_all_gather(
                tokens_grad, self.tp_group, output_split_sizes=output_split_sizes,
                event=comm_handle, stream=torch.cuda.current_stream()
            )

        return tokens_grad, comm_handle


    def token_unpermute2(self, permutated_local_input_tokens):

        # Unpermutation 1: AlltoAll output to output
        output = unpermute(
            permutated_local_input_tokens,
            self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.routing_map,
            fused=self.config.moe_permute_fusion,
        )

        # Reshape the output tensor
        output = output.view(self.hidden_shape)
        return output, None
    


class MOEAllGatherFbOverlapTokenDispatcher(MoEAllGatherTokenDispatcher):
    """
    All-Gather based Token dispatcher，支持 Forward-Backward 并行 overlap。
    把原始 token_permutation / token_unpermutation 拆成两段：
        1) token_permute1  →  async_gather_comm  →  token_permute2
        2) token_unpermute1 →  async_rs_comm   →  token_unpermute2
    """
    OVERLAP_STREAM = None

    def __init__(
        self,
        num_local_experts: int,
        local_expert_indices: List[int],
        config: TransformerConfig,
    ):
        super().__init__(num_local_experts, local_expert_indices, config)

        if MOEAllGatherFbOverlapTokenDispatcher.OVERLAP_STREAM is None:
            MOEAllGatherFbOverlapTokenDispatcher.OVERLAP_STREAM = torch.cuda.Stream(
                device=torch.cuda.current_device()
            )
        self.overlap_stream = MOEAllGatherFbOverlapTokenDispatcher.OVERLAP_STREAM
        self.local_map = None
        self.local_probs = None
        self.reversed_local_input_permutation_mapping = None
        self.hidden_shape_before_permute = None
        self.num_global_tokens = None


    def token_permute1(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        First part of token permutation: prepare data for AllGather.
        
        Args:
            hidden_states (torch.Tensor): Input token embeddings.
            probs (torch.Tensor): Router probabilities.
            routing_map (torch.Tensor): Token to expert assignment map.
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                - Hidden states for AllGather
                - Routing map for AllGather
                - Probs for AllGather
        """
        self.hidden_shape = hidden_states.shape

        event = torch.cuda.current_stream().record_event()
        # with torch.cuda.stream(self.overlap_stream):
        #     self.overlap_stream.wait_event(event)
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])
        
        # For AllGather, we need to gather all three: hidden_states, routing_map, probs
        return hidden_states, routing_map, probs



    def async_dispatch_comm(
            self, 
            hidden_states: torch.Tensor,
            routing_map: torch.Tensor,
            probs: torch.Tensor,
            wait_event: torch.cuda.Event = None
        ) -> Tuple[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.cuda.Event], 
                Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.cuda.Event]]:
        """
        Asynchronously dispatch tokens via AllGather.
        
        Args:
            hidden_states (torch.Tensor): Hidden states to dispatch
            routing_map (torch.Tensor): Routing map to dispatch
            probs (torch.Tensor): Probs to dispatch
            wait_event (torch.cuda.Event, optional): Event to wait for before starting
            
        Returns:
            Tuple of (global_hidden_states, global_routing_map, global_probs, event) 
            for hidden states, routing map, and probs
        """
        # AllGather hidden states
        _, global_hidden_states, hidden_states_event = async_all_gather(
            hidden_states,
            group=self.tp_ep_group,
            event=wait_event,
            stream=torch.cuda.current_stream() if wait_event else None,
            use_sdma=self.config.use_sdma_moe_comm,
        )
        with torch.no_grad():
            # AllGather routing map
            _, global_routing_map, routing_map_event = async_all_gather(
                routing_map,
                group=self.tp_ep_group,
                event=hidden_states_event,
                stream=torch.cuda.current_stream(),
                use_sdma=self.config.use_sdma_moe_comm,
            )
        # AllGather probabilities
        _, global_probs, probs_event = async_all_gather(
            probs,
            group=self.tp_ep_group,
            event=routing_map_event,
            stream=torch.cuda.current_stream(),
            use_sdma=self.config.use_sdma_moe_comm,
        )
        return (
            (global_hidden_states, hidden_states_event),
            (global_probs, probs_event),
            (global_routing_map, routing_map_event),
            )


    def backward_async_dispatch_comm(
        self, hidden_grad: torch.Tensor, probs_grad: torch.Tensor = None,
        routing_map_grad: torch.Tensor = None, wait_event=None
    ):
        """
        Perform asynchronous reduce scatter communication for gradients during backward.
        
        Args:
            hidden_grad: Gradient for hidden states [S*B*EP, H]
            probs_grad: Gradient for probs [S*B*EP, num_experts]
            routing_map_grad: Gradient for routing map [S*B*EP, num_experts]
            wait_event: Optional event to wait before starting communication
            
        Returns:
            Tuple containing:
            - (scattered_hidden_grad, hidden_comm_handle)
            - (scattered_probs_grad, probs_comm_handle)
            - (scattered_routing_map_grad, routing_comm_handle)
        """
        hidden_comm_handle = None
        probs_comm_handle = None
        routing_comm_handle = None
        last_comm_handle = wait_event

        if self.tp_size > 1 or self.ep_size > 1:
            # Reduce scatter for hidden_grad
            _, hidden_grad, hidden_comm_handle = async_reduce_scatter(
                hidden_grad, 
                group=self.tp_ep_group,
                event=wait_event,
                stream=torch.cuda.current_stream() if last_comm_handle else None,
                use_sdma=self.config.use_sdma_moe_comm,
            )
            
            if probs_grad is not None:
                # Reduce scatter for probs_grad
                _, probs_grad, probs_comm_handle = async_reduce_scatter(
                    probs_grad, 
                    group=self.tp_ep_group,
                    event=wait_event,
                    stream=torch.cuda.current_stream() if last_comm_handle else None,
                    use_sdma=self.config.use_sdma_moe_comm,
                )
            
            if routing_map_grad is not None:
                # Reduce scatter for routing_map_grad
                _, routing_map_grad, routing_comm_handle = async_reduce_scatter(
                    routing_map_grad, 
                    group=self.tp_ep_group,
                    event=wait_event,
                    stream=torch.cuda.current_stream() if last_comm_handle else None,
                    use_sdma=self.config.use_sdma_moe_comm,
                )
        
        return (
            (hidden_grad, hidden_comm_handle),
            (probs_grad, probs_comm_handle),
            (routing_map_grad, routing_comm_handle)
        )



    def token_permute2(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor):
        """
        Second stage of token permutation: local permutation after allgather.
        
        Args:
            hidden_states: Gathered hidden states [S*B*EP, H]
            probs: Gathered probs [S*B*EP, num_experts]
            routing_map: Gathered routing map [S*B*EP, num_experts]
            
        Returns:
            Tuple containing:
            - permuted_hidden_states: Permuted hidden states for local experts
            - permuted_probs: Permuted probs for local experts
        """
        self.hidden_shape_before_permute = hidden_states.shape
        
        # Get local routing map and probs
        self.local_map = routing_map[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()
        self.local_probs = probs[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()
        
        # Calculate tokens per expert
        tokens_per_expert = self.local_map.sum(dim=0).long().cpu()

        # Perform local permutation
        permuted_hidden_states, _, self.reversed_local_input_permutation_mapping = permute(
            hidden_states,
            self.local_map,
            num_out_tokens=tokens_per_expert.sum(),
            fused=self.config.moe_permute_fusion,
        )
        
        # Process probs
        permuted_probs = self.local_probs.T.contiguous().masked_select(
            self.local_map.T.contiguous()
        )
        
        return permuted_hidden_states, permuted_probs, tokens_per_expert


    def token_unpermute1(
        self, 
        expert_output: torch.Tensor
    ) -> torch.Tensor:
        """
        First part of token unpermutation: unpermute expert output.
        
        Args:
            expert_output (torch.Tensor): Output from experts
            
        Returns:
            torch.Tensor: Unpermuted tokens ready for ReduceScatter
        """
        # Unpermute expert outputs to original order

        unpermuted_tokens = unpermute(
            expert_output,
            self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.local_map,
            fused=self.config.moe_permute_fusion,
        )
        return unpermuted_tokens


    def async_combine_comm(
        self, 
        unpermuted_tokens: torch.Tensor,
        wait_event: torch.cuda.Event = None
    ) -> Tuple[torch.Tensor, torch.cuda.Event]:
        """
        Asynchronously combine tokens via ReduceScatter.
        
        Args:
            unpermuted_tokens (torch.Tensor): Tokens after unpermutation
            wait_event (torch.cuda.Event, optional): Event to wait for before starting
            
        Returns:
            Tuple[torch.Tensor, torch.cuda.Event]: (combined_tokens, event)
        """
        # ReduceScatter tokens back to original partition
        _, combined_tokens, event = async_reduce_scatter(
            unpermuted_tokens,
            group=self.tp_ep_group,
            event=wait_event,
            stream=torch.cuda.current_stream() if wait_event else None,
            use_sdma=self.config.use_sdma_moe_comm
        )
        return combined_tokens, event


    def backward_async_combine_comm(
        self, output_grad: torch.Tensor, bias_grad: torch.Tensor = None, wait_event=None
    ):
        """
        Perform asynchronous allgather communication for gradients during backward.
        
        Args:
            output_grad: Gradient of output [S/TP, B, H]
            bias_grad: Gradient of bias (not supported)
            wait_event: Optional event to wait before starting communication
            
        Returns:
            Tuple containing:
            - (gathered_output_grad, comm_handle)
            - (None, None) (bias is not supported)
        """
        assert bias_grad is None, "Bias is not supported in MoEAllGatherTokenDispatcher"
        
        # Reshape gradient
        output_grad = output_grad.view(-1, self.hidden_shape[-1])

        comm_handle = None
        if self.tp_size > 1 or self.ep_size > 1:
            _, gatherd_grad, comm_handle = async_all_gather(
                output_grad,
                group=self.tp_ep_group,
                event=wait_event,
                stream=torch.cuda.current_stream() if wait_event else None,
                use_sdma=self.config.use_sdma_moe_comm,
            )
        else:
            gatherd_grad = output_grad

        return gatherd_grad, comm_handle
        
    def token_unpermute2(
        self, 
        combined_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, None]:
        """
        Second part of token unpermutation: finalize output ordering.
        
        Args:
            combined_tokens (torch.Tensor): Tokens after ReduceScatter
            
        Returns:
            Tuple[torch.Tensor, None]: Final output and None (bias not supported)
        """
        # output = combined_tokens.view(self.hidden_shape)
        output = combined_tokens.unsqueeze(1)
        return output, None


    def token_permutation(
        self, hidden_states: torch.Tensor, probs: torch.Tensor, routing_map: torch.Tensor
    ):
        """Dispatch tokens to local experts. It's composed of two stages:
        (1) Gather the tokens across the expert parallel devices. After this stage,
        each device receives all of the tokens assigned to its local set of experts
        in its local HBM.
        (2) Permute the tokens locally so that they are grouped by their expert
        assignment.

        Args:
            hidden_states: 3D tensor [S/TP, B, H]. Input tokens.
            probs: 2D tensor [S/TP*B, num_experts]. Each row of probs contains
            the probility distribution across `topk` experts for one local token.
            routing_map: 2D tensor [S/TP*B, num_experts], representing token assignment to
            global experts.

        Returns:
            permuted_local_hidden_states: Permutation of tokens to local experts group.
            tokens_per_expert: the number of tokens each local expert to process.
            permuted_probs: the permuted probs of each token produced by the router.
        """
        self.hidden_shape = hidden_states.shape
        # [S/TP, B, H] -> [S*B/TP, H]
        hidden_states = hidden_states.view(-1, self.hidden_shape[-1])

        # Permute the tokens across the expert parallel devices.
        if self.tp_size > 1 or self.ep_size > 1:
            ## local_indices calculation
            with torch.no_grad():
                # [num_local_tokens, num_experts] -> [num_global_tokens, num_experts], where:
                #     num_local_tokens=(S/TP)*B, num_global_tokens=S*B*EP
                routing_map = gather_from_sequence_parallel_region(
                    routing_map, group=self.tp_ep_group
                )

            ## local_probs calculation
            # max_prob: [S/TP*B, num_experts] -> global_probs: [S*B*EP, num_experts]
            probs = gather_from_sequence_parallel_region(probs, group=self.tp_ep_group)

            # Note that this allgather spans the communication domain of TP*EP.
            #  [(S/TP)*B, H] -> [((S/TP)*B)*(TP*EP), H] = [S*B*EP, H]
            hidden_states = gather_from_sequence_parallel_region(
                hidden_states, group=self.tp_ep_group, use_global_buffer=True
            )
        self.hidden_shape_before_permute = hidden_states.shape

        # The routing map and probs that for local experts.
        self.local_map = routing_map[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()
        # probs of global token assignment to local experts.
        self.local_probs = probs[
            :, self.local_expert_indices[0] : self.local_expert_indices[-1] + 1
        ].contiguous()

        tokens_per_expert = self.local_map.sum(dim=0).long().cpu()

        (permuted_local_hidden_states, _, self.reversed_local_input_permutation_mapping) = permute(
            hidden_states,
            self.local_map,
            num_out_tokens=tokens_per_expert.sum(),
            fused=self.config.moe_permute_fusion,
        )

        self.local_probs = self.local_probs.T.contiguous().masked_select(
            self.local_map.T.contiguous()
        )

        return permuted_local_hidden_states, tokens_per_expert, self.local_probs

    def token_unpermutation(self, hidden_states: torch.Tensor, bias: torch.Tensor = None):
        """
        Reverse process of `dispatch()` which permutes the output of local
        experts locallay and across expert parallel rank into the original order to
        produce the final output.

        Args:
            hidden_states: 2D tensor [num_permuted_tokens_for_local_experts, H],
            output of local experts.
            bias (optional): The bias tensor.

        Returns:
            output_total: un-permuted updated hidden states output from all local experts
            with shape of [S/TP, B, H]
        """
        assert bias is None, "Bias is not supported in MoEAllGatherTokenDispatcher"

        # Scale the expert output prior to reduction and subsequent to local unpermutation if k > 1.
        # Unpermute the expert output and bias
        unpermuted_local_hidden = unpermute(
            hidden_states,
            self.reversed_local_input_permutation_mapping,
            restore_shape=self.hidden_shape_before_permute,
            routing_map=self.local_map,
            fused=self.config.moe_permute_fusion,
        )
        output_total = unpermuted_local_hidden

        # Unpermute the tokens across ranks.
        if self.tp_size > 1 or self.ep_size > 1:
            output_total = reduce_scatter_to_sequence_parallel_region(
                output_total.to(self.local_probs.dtype), group=self.tp_ep_group
            ).to(output_total.dtype)

        output_total = output_total.view(self.hidden_shape)
        return output_total, None

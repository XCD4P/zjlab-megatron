import torch

from megatron.core.parallel_state import (
    get_expert_tensor_parallel_group, 
    get_expert_model_parallel_group,
    get_expert_tensor_and_model_parallel_group,
    get_expert_tensor_parallel_world_size, 
    get_tensor_model_parallel_group, 
    get_tensor_model_parallel_world_size
)
from megatron.core import tensor_parallel, parallel_state
from ..transformer_block import only_recompute_activation
from .moe_layer import MoELayer
from .moe_utils import (
    permute_dense,
    save_to_aux_losses_tracker,
    MoEAuxLossAutoScaler,
    async_all_to_all,
    async_all_gather,
    forward_func,
    backward_func,
    async_reduce_scatter
)
from megatron.core.transformer.spec_utils import ModuleSpec
from .moe_utils import (AG_SHARED_EXPERTS_INPUTS,
                                                      set_gemm_backward_need_tensors, get_all2all_experts_output,
                                                      get_rs_global_hidden_states_grad_with_handle,
                                                      set_ag_tp_hidden_status)
from .grouped_mlp_overlap_backend import gmm

class MoELayerOverlapAllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, config, moe_layer: MoELayer):
        # args = get_args()
        save_tensors = []
        ctx.config = config
        ctx.input_shape = hidden_states.shape
        # input detach graph, leaf node
        hidden_states = hidden_states.detach()
        hidden_states.requires_grad = True
        ctx.use_shared_expert = moe_layer.use_shared_expert
        shared_experts_input = hidden_states
        shared_experts_allgather_handle = None

        #shared_expert_gate = ctx.shared_expert_gate

        if ctx.use_shared_expert and get_tensor_model_parallel_world_size() > 1:
            hidden_states, shared_experts_input, shared_experts_allgather_handle = async_all_gather(
                hidden_states, get_tensor_model_parallel_group(), is_use_get_global_memory_buffer=True,use_sdma=ctx.config.use_sdma_moe_comm
            )
            AG_SHARED_EXPERTS_INPUTS.append(shared_experts_input)
        else:
            shared_experts_input = hidden_states
            shared_experts_allgather_handle = None
       
        # router
        (probs, routing_map), _ = forward_func(moe_layer.router, hidden_states)

        # after router, do 2 allgather
        global_routing_map_tuple = None
        global_probs_tuple = None
        if moe_layer.config.sequence_parallel or (moe_layer.config.expert_model_parallel_size > 1):
            if isinstance(routing_map, tuple):
                global_routing_map, gr_handle = routing_map
            else:
                _, global_routing_map, gr_handle = async_all_gather(routing_map, get_expert_tensor_and_model_parallel_group(),use_sdma=ctx.config.use_sdma_moe_comm)

            
            global_routing_map_tuple = (global_routing_map, gr_handle)

            _, global_probs, gp_handle = async_all_gather(
                probs, get_expert_tensor_and_model_parallel_group(),
                use_sdma=ctx.config.use_sdma_moe_comm
            )

            global_probs_tuple = (global_probs, gp_handle)
        
        

        # 专家 ep group allgather hidden_states
        global_hidden_states_tuple = None
        if moe_layer.config.sequence_parallel or moe_layer.config.expert_model_parallel_size > 1:
          
            _, global_hidden_states, ghs_handle = async_all_gather(
                hidden_states,
                get_expert_tensor_and_model_parallel_group(),
                use_sdma=ctx.config.use_sdma_moe_comm
            )
          
            global_hidden_states = global_hidden_states.view(-1, global_hidden_states.shape[-1])
            global_hidden_states_tuple = (global_hidden_states, ghs_handle)

        # shared experts
        shared_experts_rs_handle = None
        share_experts_output = None
        rs_share_experts_output = None
        
        if ctx.use_shared_expert:
            if shared_experts_allgather_handle is not None:
                shared_experts_allgather_handle.wait()
            (share_experts_output), _ = forward_func(
                moe_layer.shared_experts, hidden_states
            )

            rs_share_experts_output = share_experts_output

        token_permutation_input = (
            global_routing_map_tuple,
            global_probs_tuple,
            global_hidden_states_tuple
        )

        # dispatch input
        save_tensors.append(probs)

        moe_layer.token_dispatcher.hidden_shape = hidden_states.shape
        (dispatched_input, tokens_per_expert, local_map, reversed_local_input_permutation_mapping), *token_permutation_input = forward_func(
            moe_layer.token_dispatcher.token_permutation, token_permutation_input
        )
     
        save_tensors.append(local_map)
        save_tensors.append(reversed_local_input_permutation_mapping)

        global_probs_detach, global_hidden_states_detach = token_permutation_input[1][0], token_permutation_input[2][0]

        global_hidden_states_detach.untyped_storage().resize_(0)
     
        save_tensors.append(global_probs_detach)
        save_tensors.append(global_hidden_states_detach)

        expert_input = (dispatched_input, tokens_per_expert)
        def func(dispatched_input, tokens_per_expert):
            expert_output, mlp_bias = moe_layer.experts(dispatched_input, tokens_per_expert)
            output, mlp_bias = moe_layer.token_dispatcher.token_unpermutation(
                expert_output, mlp_bias, reversed_local_input_permutation_mapping
            )
            return output, mlp_bias
        
        (output, mlp_bias), *_ = forward_func(func, expert_input)

        _, output_rs, token_unpermutation_rs_handle = async_reduce_scatter(
            output, parallel_state.get_expert_tensor_and_model_parallel_group(),
            use_sdma=ctx.config.use_sdma_moe_comm
        )
        ctx.token_unpermutation_output_shape = output.shape
        token_unpermutation_rs_handle.wait()
        save_tensors.append(dispatched_input)
        save_tensors.append(hidden_states)
        save_tensors.append(output)
        save_tensors.append(share_experts_output)
        ctx.save_for_backward(*save_tensors)
        #ctx.num_tokens = moe_layer.token_dispatcher.num_out_tokens

        if ctx.use_shared_expert:
            if shared_experts_rs_handle is not None:
                shared_experts_rs_handle.wait()
            output_rs = output + rs_share_experts_output
            rs_share_experts_output.untyped_storage().resize_(0)
            share_experts_output.untyped_storage().resize_(0)
        else:
            output_rs = output.detach()
        return output_rs, mlp_bias

    @staticmethod
    def backward(ctx, *args):
        config = ctx.config
        (scores, local_map, reversed_local_input_permutation_mapping,
         global_probs_detach, global_hidden_states_detach, dispatched_input,
         input_, output, share_experts_graph) = ctx.saved_tensors

        token_unpermutation_output_shape = ctx.token_unpermutation_output_shape

        ag_share_experts_grad_input = args[0]
        ag_share_experts_handle = None

        args = None
        if ag_share_experts_handle is not None:
            ag_share_experts_handle.wait()

        if share_experts_graph is not None:
            # 反向 —— 共享专家
            share_experts_graph.backward(ag_share_experts_grad_input)
      
        set_ag_tp_hidden_status(input_)
            

        ag_experts_grad_input = ag_share_experts_grad_input.view(token_unpermutation_output_shape)
        ag_share_experts_grad_input = None
        # token 重排反向 function set
        set_gemm_backward_need_tensors((dispatched_input, global_hidden_states_detach, local_map, reversed_local_input_permutation_mapping))

        # 反向 —— token 反重排 expert
        output.backward(ag_experts_grad_input)

        global_probs_grad = global_probs_detach.grad

        _, rs_global_probs_grad, rs_global_probs_grad_handle = async_reduce_scatter(
            global_probs_grad, get_expert_tensor_and_model_parallel_group(),
            use_sdma=ctx.config.use_sdma_moe_comm
        )
        rs_global_probs_grad_handle.wait()
        global_probs_grad.untyped_storage().resize_(0)

        # 反向 —— router
        backward_func(scores, rs_global_probs_grad)
      
        rs_global_hidden_states_grad, rs_handle = get_rs_global_hidden_states_grad_with_handle()
        rs_handle.wait()

        rs_global_hidden_states_grad = rs_global_hidden_states_grad.view(ctx.input_shape)
        # expert grad + shared expert grad
        rs_global_hidden_states_grad += input_.grad
        return rs_global_hidden_states_grad, None, None

class MoELayerOverlapAll2All(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, moe_layer: MoELayer):
        save_tensors = []
        ctx.input_shape = hidden_states.shape
        hidden_states = hidden_states.detach()
        hidden_states.requires_grad = True
        ctx.is_only_recompute_activation = only_recompute_activation(moe_layer.config, moe_layer.layer_number)

        # router
        with torch.enable_grad():
            scores, indices = moe_layer.router(hidden_states)

        save_tensors.append(scores)
        scores = scores.detach()
        scores.requires_grad = True
        save_tensors.append(scores)
        moe_reduce_memory = moe_layer.config.moe_reduce_memory
        #n_shared_experts = args.n_shared_experts
        ctx.use_shared_expert = moe_layer.use_shared_expert
        ctx.moe_reduce_memory = moe_reduce_memory
        ctx.moe_permute_fusion = moe_layer.config.moe_permute_fusion
        # ctx.moe_grouped_gemm_3D = moe_layer.config.moe_grouped_gemm_3D
        shared_expert_gate = moe_layer.submodules.shared_experts.params.get("gate", False)
        #group_limited_greedy = hasattr(args, 'moe_router_load_balancing_type') and args.moe_router_load_balancing_type == "group_limited_greedy"
        ctx.shared_expert_gate = shared_expert_gate

        if moe_reduce_memory == "level1" and not ctx.is_only_recompute_activation:
            ctx.activation_func = moe_layer.experts.activation_func
            ctx.hidden_size = moe_layer.experts.config.hidden_size
            ctx.num_local_experts = moe_layer.experts.num_local_experts
            ctx.weight1 = moe_layer.experts.weight1
            ctx.moe_grouped_gemm = moe_layer.token_dispatcher.config.moe_grouped_gemm
            ctx.num_local_experts = moe_layer.token_dispatcher.num_local_experts

        save_tensors.append(indices)

        if ctx.use_shared_expert:
            ctx.shared_experts = moe_layer.shared_experts
            if get_tensor_model_parallel_world_size() > 1:
                _, shared_experts_input, shared_experts_allgather_handle = async_all_gather(
                    hidden_states, get_tensor_model_parallel_group(), is_use_get_global_memory_buffer=True
                )
                AG_SHARED_EXPERTS_INPUTS.append((shared_experts_input, shared_experts_allgather_handle))
        else:
            ctx.shared_experts = None

        if shared_expert_gate:
            shared_expert_gate = moe_layer.shared_expert_gate
        else:
            shared_expert_gate = None

        (share_experts_output, dispatched_input, tokens_per_expert) = moe_layer.token_dispatcher.token_permutation(
            hidden_states, scores, indices, ctx.shared_experts, save_tensors, shared_expert_gate, ctx
        )
        if isinstance(share_experts_output, tuple):
            share_experts_output, rs_share_experts_output, rs_shared_experts_handle = share_experts_output
        else:
            rs_share_experts_output = share_experts_output
            rs_shared_experts_handle = None
        (expert_output, mlp_bias), *_ = forward_func(moe_layer.experts, (dispatched_input, tokens_per_expert, ctx))
        save_tensors.append(expert_output)

        output, mlp_bias = moe_layer.token_dispatcher.token_unpermutation(expert_output, mlp_bias, save_tensors)

        save_tensors.append(None)
        save_tensors.append(None)

        #save_tensors.append(output)
        save_tensors.append(hidden_states)

        if moe_reduce_memory == "level1" and not ctx.is_only_recompute_activation:
            ctx.tokens_per_expert = tokens_per_expert

        ctx.output_splits = moe_layer.token_dispatcher.output_splits
        ctx.input_splits = moe_layer.token_dispatcher.input_splits
        ctx.router_topk = moe_layer.token_dispatcher.router_topk
        if ctx.use_shared_expert:
            if rs_shared_experts_handle is not None:
                rs_shared_experts_handle.wait()
            output_sum = output + rs_share_experts_output
            output.untyped_storage().resize_(0)
            share_experts_output.untyped_storage().resize_(0)
        else:
            output_sum = output.detach()

        save_tensors.append(share_experts_output)
        if hasattr(moe_layer.token_dispatcher, 'global_input_tokens_local_experts_indices'):
            save_tensors.append(moe_layer.token_dispatcher.global_input_tokens_local_experts_indices)
        else:
            save_tensors.append(None)
        ctx.save_for_backward(*save_tensors)
        return output_sum, mlp_bias

    @staticmethod
    def backward(ctx, *args):
        shared_expert_gate = ctx.shared_expert_gate
        moe_reduce_memory = ctx.moe_reduce_memory

        (route_graph, detach_scores,
         indices,
         permute1_graph,
         permute2_input_detach, permute2_graph,
         experts_graph,
         unpermute1_input_detach, unpermute1_graph,
         unpermute2_input_detach, unpermute2_graph, l_aux_graph, l_aux_detach,
         detach_input, share_experts_graph,
         global_input_tokens_local_experts_indices,
         ) = ctx.saved_tensors

        use_shared_expert = ctx.use_shared_expert
        #moe_tp_extend_ep = global_args.moe_tp_extend_ep

        output_splits = ctx.output_splits
        input_splits = ctx.input_splits
        router_topk = ctx.router_topk
        
        set_gemm_backward_need_tensors(
            ((detach_input, indices, router_topk, global_input_tokens_local_experts_indices),
             permute2_input_detach, permute2_graph,
             output_splits, input_splits))

        if use_shared_expert:
            if get_tensor_model_parallel_world_size() > 1 and not shared_expert_gate:
                _, backward_ag_shared, backward_ag_shared_handle = async_all_gather(
                    args[0], get_tensor_model_parallel_group()
                )
            else:
                backward_ag_shared = args[0]
                backward_ag_shared_handle = None

        if moe_reduce_memory == "level1" and not ctx.is_only_recompute_activation:
            with torch.no_grad():
                if get_tensor_model_parallel_world_size() > 1 and use_shared_expert:
                    _, shared_experts_input, shared_experts_allgather_handle = async_all_gather(
                        detach_input, get_tensor_model_parallel_group(), is_use_get_global_memory_buffer=True
                    )
                    AG_SHARED_EXPERTS_INPUTS.append((shared_experts_input, shared_experts_allgather_handle))
                    if get_tensor_model_parallel_world_size() != get_expert_tensor_parallel_world_size():
                        torch.cuda.synchronize()
                if get_tensor_model_parallel_world_size() == get_expert_tensor_parallel_world_size() \
                            and get_tensor_model_parallel_world_size() > 1:
                    detach_input = tensor_parallel.all_to_all_sp2hp(detach_input)

                permutated_local_input_tokens, _ = permute_dense(
                    detach_input.view(-1, detach_input.shape[-1]), indices, moe_permute_use_fused=ctx.moe_permute_fusion
                )

                # Recompute expert parallel AlltoAll communication
                ep_group = parallel_state.get_expert_model_parallel_group()
   
                _, global_input_tokens, permute1_ep_all_to_all_handle = async_all_to_all(
                    permutated_local_input_tokens,
                    ctx.output_splits,
                    ctx.input_splits,
                    ep_group,
                )        

        unpermute2_graph.backward(args[0])
        unpermute2_graph = None

        if moe_reduce_memory == "level1" and not ctx.is_only_recompute_activation:
            if use_shared_expert:
                with torch.no_grad():
                    # Recompute mm1 and act of shared experts
                    shared_fc1_out, bias_parallel = ctx.shared_experts.linear_fc1(detach_input)
                    shared_act_out = ctx.shared_experts.activation_function(shared_fc1_out, bias_parallel)
                    shared_act_out_size = shared_act_out.untyped_storage().size()
                    ctx.shared_act_out.untyped_storage().resize_(shared_act_out_size)
                    ctx.shared_act_out.untyped_storage().copy_(shared_act_out.untyped_storage())
                    shared_act_out.untyped_storage().resize_(0)
                    shared_fc1_out_size = shared_fc1_out.untyped_storage().size()
                    ctx.shared_fc1_out.untyped_storage().resize_(shared_fc1_out_size)
                    ctx.shared_fc1_out.untyped_storage().copy_(shared_fc1_out.untyped_storage())
                    shared_fc1_out.untyped_storage().resize_(0)
                if backward_ag_shared_handle is not None:
                    backward_ag_shared_handle.wait()
                share_experts_graph.backward(backward_ag_shared)
                share_experts_graph = None
                if backward_ag_shared_handle is not None:
                    backward_ag_shared.untyped_storage().resize_(0)
                ctx.shared_act_out.untyped_storage().resize_(0)
                ctx.shared_fc1_out.untyped_storage().resize_(0)

            permute1_ep_all_to_all_handle.wait()
            permutated_local_input_tokens.untyped_storage().resize_(0)

        ep_group = parallel_state.get_expert_model_parallel_group()
        #if moe_tp_extend_ep:
        #    ep_group = parallel_state.get_tensor_and_expert_parallel_group()

        #torch.cuda.current_stream().synchronize() if use_sdma
        _, unpermute1_backward_input, handle = async_all_to_all(
            unpermute2_input_detach.grad,
            output_splits,
            input_splits,
            ep_group,
            use_sdma=False,
        )

        if moe_reduce_memory == "level1" and not ctx.is_only_recompute_activation:
            with torch.no_grad():
                if ctx.num_local_experts > 1:
                    # Recompute permutation2
                    global_input_tokens, _ = permute_dense(
                        global_input_tokens, global_input_tokens_local_experts_indices, moe_permute_use_fused=ctx.moe_permute_fusion
                    )
                    if get_tensor_model_parallel_world_size() == get_expert_tensor_parallel_world_size() and \
                            get_tensor_model_parallel_world_size() > 1 and ctx.moe_grouped_gemm:
                        global_input_tokens = tensor_parallel.all_gather_last_dim_from_tensor_parallel_region(
                            global_input_tokens
                        )
                # Recompute mm1 and act
                input_, mm1_out, act_out = ctx.recompute_tensors
                ctx.recompute_tensors = None
                if global_input_tokens.nelement() != 0:
                    # w1 = ctx.weight1.view(ctx.num_local_experts, ctx.hidden_size, -1) if not ctx.moe_grouped_gemm_3D else ctx.weight1
                    w1 = ctx.weight1.view(ctx.num_local_experts, ctx.hidden_size, -1)
                    mm1_out_ = gmm(global_input_tokens, w1, ctx.tokens_per_expert, trans_a=False, trans_b=False)
                else:
                    # w1 = ctx.weight1.view(ctx.hidden_size, -1) if not ctx.moe_grouped_gemm_3D else ctx.weight1
                    w1 = ctx.weight1.view(ctx.hidden_size, -1)
                    mm1_out_ = torch.matmul(global_input_tokens, w1)

                act_out_ = ctx.activation_func(mm1_out_)
                act_out_size = act_out_.untyped_storage().size()
                act_out.untyped_storage().resize_(act_out_size)
                act_out.untyped_storage().copy_(act_out_.untyped_storage())
                act_out = None
                act_out_.untyped_storage().resize_(0)
                mm1_out_size = mm1_out_.untyped_storage().size()
                mm1_out.untyped_storage().resize_(mm1_out_size)
                mm1_out.untyped_storage().copy_(mm1_out_.untyped_storage())
                mm1_out = None
                mm1_out_.untyped_storage().resize_(0)
                input_size = global_input_tokens.untyped_storage().size()
                input_.untyped_storage().resize_(input_size)
                input_.untyped_storage().copy_(global_input_tokens.untyped_storage())
                input_ = None
                global_input_tokens.untyped_storage().resize_(0)
            ctx.activation_func = None
            ctx.hidden_size = None
            ctx.num_local_experts = None
            ctx.weight1 = None
            ctx.moe_grouped_gemm = None
            ctx.num_local_experts = None
            ctx.input_splits = None
            ctx.output_splits = None

        elif share_experts_graph is not None:
            if backward_ag_shared_handle is not None:
                backward_ag_shared_handle.wait()
            share_experts_graph.backward(backward_ag_shared)
            share_experts_graph = None
            if backward_ag_shared_handle is not None:
                backward_ag_shared.untyped_storage().resize_(0)
        
        if handle is not None:
            handle.wait()
            unpermute2_input_detach.grad.untyped_storage().resize_(0)

        backward_func(unpermute1_graph, unpermute1_backward_input)
        unpermute1_backward_input.untyped_storage().resize_(0)
        #try:
        backward_func(experts_graph, unpermute1_input_detach.grad)
        unpermute1_input_detach.grad.untyped_storage().resize_(0)

        permute1_backward_input, bw_permute1_ep_all2all_handle = get_all2all_experts_output()
        bw_permute1_ep_all2all_handle.wait()

        permute2_input_detach.grad.untyped_storage().resize_(0)
        
        backward_func(permute1_graph, permute1_backward_input)
        permute1_backward_input.untyped_storage().resize_(0)
        if l_aux_graph is not None:
            l_aux_graph.backward(l_aux_detach.grad, retain_graph=True)

        #if moe_reduce_memory != "disable":
        #    if ctx.router_topk > 1:
        #        stream, matmul_output_grad, unpermuted_tokens = get_prob_backward_need_tensors()
        #        torch.cuda.current_stream().wait_stream(stream)
        #        probs_grad = (matmul_output_grad * unpermuted_tokens).sum(-1).squeeze(-1)
        #        route_graph.backward(probs_grad)
        #    ctx.router_topk = None
        #else:
        route_graph.backward(detach_scores.grad)
        route_graph = None
        grad_output = detach_input.grad
        return grad_output, None

# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.

"""Sample Generate GPT"""
import os
import sys
import torch
import megatron
from megatron.training import get_args
from megatron.training import get_model
from megatron.training import print_rank_0
from megatron.training.initialize import initialize_megatron
from megatron.training.tokenizer import build_tokenizer
from megatron.training.checkpointing import load_checkpoint
# from megatron.core import mpu
# from megatron_patch.arguments import get_patch_args
from megatron.inference.text_generation import generate_and_post_process
from megatron.core import parallel_state


# path_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
# sys.path.append(os.path.join(path_dir, "zj_examples"))
from pretrain_gpt import model_provider
from megatron.core.inference.contexts import BaseInferenceContext
from megatron.core.inference.contexts import StaticInferenceContext
from megatron.core.inference.model_inference_wrappers.inference_wrapper_config import (
    InferenceWrapperConfig,
)


import numpy as np
import random
seed=42
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)

def add_text_generate_args(parser):
    # parser = get_patch_args(parser)
    return parser


def setup_activation_saving(model, layers_to_capture, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    def save_tensor(layer_idx, name, tensor):
        global pp_rank, layers_per_pp
        layer_idx_global = layer_idx + layers_per_pp * pp_rank
        fname = f"mg_layer_{layer_idx_global}_{name}.pt"
        fpath = os.path.join(save_dir, fname)
        torch.save(tensor.detach().clone().cpu(), fpath)

    def make_hook(layer_idx, name):
        def hook(module, input, output):
            out_tensor = output[0] if isinstance(output, tuple) else output
            save_tensor(layer_idx, name, out_tensor)
        return hook

    def make_pre_hook(layer_idx, name):
        def pre_hook(module, input):
            inp_tensor = input[0]
            save_tensor(layer_idx, name, inp_tensor)
        return pre_hook

    decoder = model.language_model.module.decoder if hasattr(model, 'language_model') else model.module.decoder
    
    global_idx_range = [i for i in range(args.num_layers)]

    target_indices = sorted(set(layers_to_capture) & set(global_idx_range)) # 交集
    # print(f'global_idx_range is {global_idx_range}')
    # print(f'layers_to_capture is {layers_to_capture}')
    # print(f'target_indices is {target_indices}')
    target_indices = [i - layers_per_pp*pp_rank for i in target_indices if i>=layers_per_pp*pp_rank and i<layers_per_pp*(pp_rank+1)]
    # print(f'target_indices local is {target_indices}')

    if len(target_indices) == 0:
        return
    
    print(f"[pp_rank{pp_rank}] Capturing layers: {target_indices} (total {args.num_layers} layers)")    
    for idx in target_indices:
        idx_global = idx + layers_per_pp * pp_rank
        layer_module = decoder.layers[idx]
        print(f"[pp_rank{pp_rank}] Registering hooks on layer {idx_global}")

        # 1. layer input
        layer_module.register_forward_hook(make_hook(idx, "input"))

        # 2. attn_input = after input_layernorm
        if hasattr(layer_module, 'input_layernorm'):
            layer_module.input_layernorm.register_forward_hook(
                make_hook(idx, "attn_input")
            )

        # 3. attn_output = after self_attention.linear_proj
        if hasattr(layer_module.self_attention, 'linear_proj'):
            layer_module.self_attention.linear_proj.register_forward_hook(
                make_hook(idx, "attn_output")
            )

        # 4. mlp_input = after pre_mlp_layernorm
        if hasattr(layer_module, 'pre_mlp_layernorm'):
            layer_module.pre_mlp_layernorm.register_forward_hook(
                make_hook(idx, "mlp_input")
            )
            # # 同时作为 moe_input
            # layer_module.pre_mlp_layernorm.register_forward_hook(
            #     make_hook(idx, "moe_input")
            # )

        mlp = getattr(layer_module, 'mlp', None)
        if not mlp:
            continue

        # moe
        if hasattr(mlp, 'router') and hasattr(mlp, 'experts'):
            # 5. gate_input = router 输入
            if hasattr(mlp.router, 'forward'):
                mlp.router.register_forward_pre_hook(
                    make_pre_hook(idx, "gate_input")
                )

            # local experts
            local_experts = getattr(mlp.experts, 'local_experts', [])
            for exp_idx, expert in enumerate(local_experts):
                exp_idx_global = exp_idx + experts_per_ep * ep_rank
                # 6. local expert input
                if hasattr(expert, 'linear_fc1'):
                    expert.linear_fc1.register_forward_pre_hook(
                        make_pre_hook(idx, f"expert_input_{exp_idx_global}")
                    )
                # 7. local expert output
                if hasattr(expert, 'linear_fc2'):
                    expert.linear_fc2.register_forward_hook(
                        make_hook(idx, f"expert_output_{exp_idx_global}")
                    )

            # shared expert
            if hasattr(mlp, 'shared_experts'):
                shared_exp = mlp.shared_experts
                # 8. shared expert input
                if hasattr(shared_exp, 'linear_fc1'):
                    shared_exp.linear_fc1.register_forward_pre_hook(
                        make_pre_hook(idx, "share_expert_input")
                    )
                # 9. shared expert output
                if hasattr(shared_exp, 'linear_fc2'):
                    shared_exp.linear_fc2.register_forward_hook(
                        make_hook(idx, "share_expert_output")
                    )

            # 10. Final MOE output: mlp 输出（路由合并后）
            mlp.register_forward_hook(
                make_hook(idx, "moe_output")
            )


        # 11. mlp_output
        if hasattr(mlp, 'linear_fc2'):
            # dense
            mlp.linear_fc2.register_forward_hook(
                make_hook(idx, "mlp_output")
            )
        else:
            # moe
            mlp.register_forward_hook(
                make_hook(idx, "mlp_output")
            )

    print(f"[pp_rank{pp_rank}] Hooks set up. Activations will be saved to: {save_dir}")


if __name__ == "__main__":
    global pp_size, ep_size, pp_rank, ep_rank, layers_per_pp, experts_per_ep
    initialize_megatron(extra_args_provider=add_text_generate_args,
                        args_defaults={'tokenizer_type': 'GPT2BPETokenizer',
                                       'no_load_rng': True,
                                       'no_load_optim': True})
    args = get_args()
    build_tokenizer(args)
    
    model = get_model(model_provider, wrap_with_ddp=False)
    _ = load_checkpoint(model, None, None)
    model = model[0]
    model.eval()


    # pp_size = args.pipeline_model_parallel_size
    # ep_size = args.expert_model_parallel_size
    # pp_rank = parallel_state.get_pipeline_model_parallel_rank()
    # ep_rank = parallel_state.get_expert_model_parallel_rank()
    # layers_per_pp = int(args.num_layers / pp_size)
    # experts_per_ep = int(args.num_experts / ep_size)
    # print_rank_0(f'layers_per_pp = {layers_per_pp}')
    # print_rank_0(f'experts_per_ep = {experts_per_ep}')

    # setup_activation_saving(
    #     model,
    #     layers_to_capture=[i for i in range(40)],
    #     save_dir="./mg_infere_output"
    # )


    # prompts = ["Hello, who are you?", 
    #             "What is the result of 1+1?"]
    inference_wrapper_config = InferenceWrapperConfig(
        hidden_size=args.hidden_size,
        inference_batch_times_seqlen_threshold=args.inference_batch_times_seqlen_threshold,
        fp32_residual_connection=args.fp32_residual_connection,
        params_dtype=args.params_dtype,
        padded_vocab_size=args.padded_vocab_size,
        # inference_max_requests=args.inference_max_requests,
        inference_max_requests=8,
        inference_max_seq_length=args.inference_max_seq_length,
    )
    inference_context = StaticInferenceContext.from_config(inference_wrapper_config)
    prompts = ["Hello, who are you?"]
    # prompts = ["北京林业大学生物科学与技术学院食品学科教师研究团队在国际食品顶级期刊《Trends in Food Science & Technology》(IF=16.002)发表了题为\"Natural antimicrobial lipopeptides secreted by Bacillus spp. and their application in food preservation, a critical review\"的综述论文。文章报道了"]
    with torch.no_grad():
        outputs = generate_and_post_process(model=model,
                                inference_context=inference_context,
                                prompts=prompts,
                                tokens_to_generate=32,
                                top_k_sampling=1,
                                top_p_sampling=0.0,
                                temperature=1e-9,
                                random_seed=seed
                                )
    if torch.distributed.get_rank() == 0:
        outputs = outputs[0] if outputs is not None else []
        for i in range(len(prompts)):
            print(f'\n[Sample {i+1}] \nPrompt: {prompts[i]} \nGenerated: {outputs[i]}')

# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
#  Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from megatron.core.transformer.moe.router import  TopKRouter
from megatron.core.transformer.moe.router_patch import TopKRouter as TopKRouterFuse
from megatron.core.transformer.moe.moe_layer import  BaseMoELayer
from megatron.core.transformer.spec_utils import build_module


class FbOverlapMoELayer(BaseMoELayer):
    def __init__(self, config, submodules=None, layer_number=None):
        self.submodules = submodules
        # shared_expert two param mutual conversion
        super(FbOverlapMoELayer, self).__init__(config, layer_number)

        self.moe_layer_recompute = False

        # Initialize router
        if self.config.moe_router_fusion:
            self.router = TopKRouterFuse(config=self.config)
        else:
            self.router = TopKRouter(config=self.config)

        if not hasattr(self.config, 'shared_expert_gate'):
            self.config.shared_expert_gate = None

        # Initialize experts
        if not (self.config.moe_grouped_gemm or self.config.moe_batched_gemm):
            raise ValueError(
                f"use fb overlap should open moe_grouped_gemm or moe_batched_gemm"
            )
        # Initialize experts
        self.experts = build_module(self.submodules.experts, self.num_local_experts, self.config)

        # Initialize token dispatcher
        if self.config.moe_token_dispatcher_type == 'alltoall':
            from .token_dispatcher import MOEAlltoAllFbOverlapTokenDispatcher
            self.token_dispatcher = MOEAlltoAllFbOverlapTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        else:
            from .token_dispatcher import MOEAllGatherFbOverlapTokenDispatcher
            self.token_dispatcher = MOEAllGatherFbOverlapTokenDispatcher(
                self.num_local_experts, self.local_expert_indices, config=self.config
            )
        # Initialize shared experts
        if self.use_shared_expert:
            self.shared_experts = build_module(self.submodules.shared_experts, config=self.config)
            # fb overlap set shared expert overlap by default
            self.shared_expert_overlap = True

    def forward(self, hidden_states):
        # FB overlap will not call forward for entire MoE Layer
        pass
# 2024-2025 Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron_patch.megatron_patch_730.model.llama2.fused_rms_norm import MixedFusedRMSNorm as RMSNorm
from megatron.core.fusions.fused_layer_norm import FusedLayerNorm as LayerNorm

class Norm:
    """
    A conditional wrapper to initialize an instance of Transformer-Engine's
    `LayerNorm` or `RMSNorm` based on input
    """

    # TODO should we ditch normalization config and just use spec to choose LayerNorm vs RMSNorm?
    def __new__(
        cls, config: TransformerConfig, hidden_size: int, eps: float = 1e-5,
    ):
        if config.normalization == "LayerNorm":

            instance = LayerNorm(
                config=config,
                hidden_size=config.hidden_size,
                eps=config.layernorm_epsilon,
                persist_layer_norm=config.persist_layer_norm,
                zero_centered_gamma=config.layernorm_zero_centered_gamma)

        elif config.normalization == "RMSNorm":

            instance = RMSNorm(
                config.hidden_size,
                eps=config.layernorm_epsilon,
                no_persist_layer_norm=not config.persist_layer_norm,
                sequence_parallel=config.sequence_parallel)

        else:
            raise Exception('Only LayerNorm and RMSNorm are curently supported')

        return instance

# Args ref from https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/configs/config_671B.json
# modify from https://github.com/feifeibear/DPSKV3MFU/blob/main/dpskv3_flops.py
from megatron.core.transformer.transformer_config import TransformerConfig, MLATransformerConfig

class MFU():
    def __init__(
            self,
            config: TransformerConfig,
            args
        ):
        self.config = config
        self.hidden_size = self.config.hidden_size
        self.ffn_hidden_size = self.config.ffn_hidden_size
        self.moe_ffn_hidden_size = self.config.moe_ffn_hidden_size 
        len_empty_layers = len(self.config.empty_layers) if isinstance(self.config.empty_layers, set) else 0
        self.n_layers = self.config.num_layers - len_empty_layers
        self.n_heads = self.config.num_attention_heads
        self.head_dim = self.config.hidden_size // self.config.num_attention_heads

        if self.config.moe_shared_expert_intermediate_size is not None:
            self.moe_shared_expert_intermediate_size = self.config.moe_shared_expert_intermediate_size
        else:
            self.moe_shared_expert_intermediate_size = 0

        self.num_moe_experts = self.config.num_moe_experts
        self.moe_router_topk = self.config.moe_router_topk
        self.dtype = self.config.params_dtype
        if self.config.mtp_num_layers is None:
            self.mtp_num_layers = 0
        else:
            self.mtp_num_layers = self.config.mtp_num_layers

        self.args = args
        self.swiglu = self.args.swiglu
        self.bs = self.args.micro_batch_size
        self.vocab_size = self.args.padded_vocab_size
        self.seq_len = self.args.seq_length

        if self.num_moe_experts is not None:
            if isinstance(self.config.moe_layer_freq, int):
                moe_layer_pattern = [
                    1 if (i % self.config.moe_layer_freq == 0) else 0 for i in range(self.config.num_layers)
                ]
            elif isinstance(self.config.moe_layer_freq, list):
                moe_layer_pattern = self.config.moe_layer_freq
                assert len(moe_layer_pattern) == self.config.num_layers, (
                    f"Invalid length of moe_layer_pattern: {len(moe_layer_pattern)}, "
                    f"expected {self.config.num_layers}, "
                    f"current moe layer pattern: {self.config.moe_layer_freq}"
                )
            else:
                raise ValueError(
                    f"Invalid moe_layer_freq: {type(self.config.moe_layer_freq)}, {self.config.moe_layer_freq}"
                )
            self.n_dense_layers = moe_layer_pattern.count(0)
        else:
            self.n_dense_layers = self.config.num_layers

        self.n_expert_groups = self.config.moe_router_num_groups
        self.n_limited_groups = self.config.moe_router_group_topk

        if self.config.multi_latent_attention:
            self.v_head_dim = self.config.v_head_dim
            self.q_lora_rank = self.config.q_lora_rank
            self.kv_lora_rank = self.config.kv_lora_rank
            self.qk_nope_head_dim = self.config.qk_head_dim
            self.qk_rope_head_dim = self.config.qk_pos_emb_head_dim


    def cal_embed_fwd_flops(self):
        #embedding layer
        return 2 * self.bs * self.seq_len * self.hidden_size

    def cal_head_fwd_flops(self):
        #lm head layer
        return 2 * self.bs * self.seq_len * self.hidden_size * self.vocab_size

    def cal_attn_fwd_flops(self):
        # qkv_proj:  For normal attention without groups, num_query_groups == num_attention_heads, so these two will be the same
        self.query_projection_size = self.config.kv_channels * self.config.num_attention_heads
        self.kv_projection_size = self.config.kv_channels * self.config.num_query_groups
        qkv_proj = 2 * self.bs * self.seq_len * self.hidden_size * (self.query_projection_size + 2 * self.kv_projection_size)
        # print('qkv_proj', qkv_proj)
        #GQA and MHA are the same flops, calculate MHA hear
        flops = 2 * self.bs * self.n_heads * self.seq_len  * self.head_dim * self.seq_len
        flops += 2 * self.bs * self.n_heads * self.seq_len * self.seq_len  * self.head_dim
        # print('flops', flops)
        #flash attn output : self.bs * self.seq_len  * self.hidden_size
        #weight : self.hidden_size * self.query_projection_size
        wo_flops = 2 *  self.bs * self.seq_len  * self.hidden_size * self.query_projection_size
        # print('wo_flops', wo_flops)
        return qkv_proj + flops / 2 + wo_flops

    def cal_mla_attn_fwd_flops(self):
        # score = Q x K^T /2 double to causal
        # scores = torch.einsum("bshd,bthd->bsht", q, self.k_cache[:bsz, :end_pos]) * self.softmax_scale -> [bs, seq_len, seq_len]
        flops = 2 * self.bs * self.seq_len * self.seq_len * self.n_heads * self.qk_head_dim

        # score x V
        # x = torch.einsum("bsht,bthd->bshd", scores, self.v_cache[:bsz, :end_pos]) -> [bs, seq_len, args.n_heads, args.v_head_dim]
        flops += 2 * self.bs * self.seq_len * self.seq_len * self.n_heads * self.v_head_dim

        return flops / 2

    def cal_mla_fwd_flops(self):
        flops = 0

        # 192
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        # Q down + up
        # q = self.wq_b(self.q_norm(self.wq_a(x))) -> [bs, seq_len, (args.n_heads * args.qk_head_dim)]
        flops += 2 * self.bs * self.seq_len * self.hidden_size * self.q_lora_rank
        flops += 2 * self.bs * self.seq_len * self.q_lora_rank * self.n_heads * self.qk_head_dim

        # KV down
        # kv = self.wkv_a(x) -> [bs, seq_len, (args.kv_lora_rank + args.qk_rope_head_dim)]
        flops += 2 * self.bs * self.seq_len * self.hidden_size * (self.kv_lora_rank + self.qk_rope_head_dim)

        # KV up
        # kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # kv = self.wkv_b(self.kv_norm(kv)) -> [bs, seq_len, (args.n_heads * args.qk_head_dim)]
        flops += 2 * self.bs * self.seq_len * self.kv_lora_rank * self.n_heads * (self.qk_nope_head_dim + self.v_head_dim)

        # attn
        flops += self.cal_mla_attn_fwd_flops()

        # x = self.wo(x.flatten(2))
        flops += 2 * self.bs * self.seq_len * self.n_heads * self.v_head_dim * self.hidden_size

        return flops

    def cal_moe_fwd_flops(self):
        mlp_times = 3 if self.swiglu else 2
        flops = 0
        flops += 2 * self.bs * self.seq_len * self.hidden_size * self.moe_ffn_hidden_size * mlp_times
        flops += self.bs * self.seq_len * self.moe_ffn_hidden_size

        return flops

    def cal_mlp_fwd_flops(self):
        mlp_times = 3 if self.swiglu else 2 #3 for llama and 2 for gpt
        flops = 2 * self.bs * self.seq_len * self.hidden_size * self.ffn_hidden_size * mlp_times
        flops += self.bs * self.seq_len * self.ffn_hidden_size
        return flops

    def cal_moe_shared_experts_fwd_flops(self):
        mlp_times = 3 if self.swiglu else 2 #3 for llama and 2 for gpt
        flops = 2 * self.bs * self.seq_len * self.hidden_size * self.moe_shared_expert_intermediate_size * mlp_times
        flops += self.bs * self.seq_len * self.moe_shared_expert_intermediate_size
        return flops

    def cal_fwd_flops(self):
        """
            flops (TFLOPS) per forward
        """
        #embedding:
        flops_embed = self.cal_embed_fwd_flops() * (1 + self.mtp_num_layers)

        #attention:
        if self.config.multi_latent_attention:
            flops_attn = self.cal_mla_fwd_flops()  * (self.n_layers + self.mtp_num_layers)
        else:
            flops_attn = self.cal_attn_fwd_flops()  * (self.n_layers + self.mtp_num_layers)

        #mlp
        if self.num_moe_experts:
            flops_mlp = self.cal_mlp_fwd_flops()  * (self.n_dense_layers + self.mtp_num_layers)
            flops_moe = self.cal_moe_fwd_flops()  * self.moe_router_topk * (self.n_layers - self.n_dense_layers + self.mtp_num_layers)
            flops_moe_shared_experts =  self.cal_moe_shared_experts_fwd_flops() * (self.n_layers - self.n_dense_layers + self.mtp_num_layers)
            flops_mlp = flops_mlp + flops_moe + flops_moe_shared_experts
        else:
            flops_mlp = self.cal_mlp_fwd_flops()  * self.n_layers

        #lm head
        flops_head = self.cal_head_fwd_flops() * (1 + self.mtp_num_layers)


        flops = flops_embed + flops_attn +  flops_mlp + flops_head
        # print(f"FWD Flops: {flops/1e12} TFLOPS, ")
        # print(f"flops_embed: {flops_embed/1e12} TFLOPS,  flops_attn: {flops_attn/1e12} TFLOPS,   flops_mlp: {flops_mlp/1e12} TFLOPS, flops_head: {flops_head/1e12} TFLOPS")
        return flops

    def get_mfu(self, tgs, device_tflops):
        # input:
            # tgs
            # tflops for device
        #output:
            #mfu
        fwd_flops = self.cal_fwd_flops()
        bwd_flops = fwd_flops * 2
        flops_per_mbs = fwd_flops + bwd_flops
        Tflops = flops_per_mbs / self.seq_len / self.bs  * tgs / 1e12
        mfu = Tflops / device_tflops
        return round(mfu, 4)

if __name__ == '__main__':

    class Args():
        def __init__(self) -> None:
            self.swiglu = True
            self.micro_batch_size = 1
            self.padded_vocab_size = 32768
            self.seq_length = 4096
    args = Args()
    config = MLATransformerConfig(
        num_layers= 8, #61
        hidden_size=2048,
        num_attention_heads=16,
        ffn_hidden_size=10944,
        moe_ffn_hidden_size = 1408,
        num_moe_experts = 64,
        moe_router_topk = 6,
        moe_shared_expert_intermediate_size = 2816,
        moe_router_num_groups = 8,
        moe_router_group_topk = 4,
        v_head_dim = 128,
        q_lora_rank = 1536,
        kv_lora_rank =512,
        qk_head_dim = 128,
        qk_pos_emb_head_dim = 64,
        multi_latent_attention= True,
        add_bias_linear=False,
        mtp_num_layers=1,
        moe_layer_freq = [0,1,1,1,1,1,1,1],
    )
    mfu = MFU(config, args)
    print(mfu.get_mfu(1900, 240))

"""Nulzor-3M Hugging Face PretrainedConfig with full module toggles."""

from __future__ import annotations

from typing import Dict, List, Optional
from transformers import PretrainedConfig


DEFAULT_DIGIT_TOKEN_IDS = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12]


class NulzorConfig(PretrainedConfig):
    model_type = "nulzor"
    architectures = ["NulzorForCausalLM"]

    def __init__(
        self,
        vocab_size: int = 4096,
        hidden_size: int = 144,
        num_hidden_layers: int = 8,
        intermediate_size: int = 352,
        max_position_embeddings: int = 1024,
        gdn_num_heads: int = 3,
        gdn_head_dim: int = 48,
        gdn_conv_kernel: int = 4,
        gdn_chunk_size: int = 32,
        num_attention_heads: int = 3,
        num_key_value_heads: int = 1,
        head_dim: int = 48,
        rope_dim: int = 24,
        rope_theta: float = 10000.0,
        logit_softcap: float = 15.0,
        rms_norm_eps: float = 1e-6,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        bos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        block_types: Optional[List[str]] = None,
        layer_types: Optional[List[str]] = None,
        digit_token_ids: Optional[List[int]] = None,
        # Auxiliary module toggles (ablation-ready per Sec 3.7)
        use_gdn2: bool = True,
        use_attn_res: bool = True,
        use_unet: bool = True,
        use_smear: bool = True,
        use_bigram: bool = True,
        bigram_buckets: int = 1024,
        bigram_dim: int = 16,
        use_abacus: bool = True,
        abacus_max_run: int = 32,
        abacus_dim: int = 16,
        use_cope: bool = True,
        use_xsa: bool = True,
        use_vres: bool = True,
        use_x0_lambda: bool = True,
        use_qk_gain: bool = True,
        qk_gain_init: float = 5.0,
        smear_init: float = -3.0,
        # Optional / out-of-scope toggles (default OFF to preserve INV-01)
        gdn_decay_bias: bool = False,
        use_ln_scale: bool = False,
        units_first: bool = False,
        # Training-only module toggles (stripped at export -> 0 shipped)
        use_mtp: bool = False,
        mtp_weight: float = 0.2,
        use_spab: bool = False,
        spab_buckets: int = 4_000_000,
        spab_window: int = 32,
        # Execution flags
        gdn_use_chunked: bool = True,
        use_cache: bool = True,
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            bos_token_id=bos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            use_cache=use_cache,
            **kwargs,
        )
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.intermediate_size = int(intermediate_size)
        self.max_position_embeddings = int(max_position_embeddings)
        self.gdn_num_heads = int(gdn_num_heads)
        self.gdn_head_dim = int(gdn_head_dim)
        self.gdn_conv_kernel = int(gdn_conv_kernel)
        self.gdn_chunk_size = int(gdn_chunk_size)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.rope_dim = int(rope_dim)
        self.rope_theta = float(rope_theta)
        self.logit_softcap = float(logit_softcap)
        self.rms_norm_eps = float(rms_norm_eps)
        resolved_blocks = block_types if block_types is not None else layer_types
        self.block_types = (
            list(resolved_blocks)
            if resolved_blocks is not None
            else (["gdn2", "gdn2", "gdn2", "gqa"] * 2 if use_gdn2 else ["gqa"] * num_hidden_layers)
        )
        self.digit_token_ids = (
            list(digit_token_ids) if digit_token_ids is not None else list(DEFAULT_DIGIT_TOKEN_IDS)
        )

        self.use_gdn2 = bool(use_gdn2)
        self.use_attn_res = bool(use_attn_res)
        self.use_unet = bool(use_unet)
        self.use_smear = bool(use_smear)
        self.use_bigram = bool(use_bigram)
        self.bigram_buckets = int(bigram_buckets)
        self.bigram_dim = int(bigram_dim)
        self.use_abacus = bool(use_abacus)
        self.abacus_max_run = int(abacus_max_run)
        self.abacus_dim = int(abacus_dim)
        self.use_cope = bool(use_cope)
        self.use_xsa = bool(use_xsa)
        self.use_vres = bool(use_vres)
        self.use_x0_lambda = bool(use_x0_lambda)
        self.use_qk_gain = bool(use_qk_gain)
        self.qk_gain_init = float(qk_gain_init)
        self.smear_init = float(smear_init)

        self.gdn_decay_bias = bool(gdn_decay_bias)
        self.use_ln_scale = bool(use_ln_scale)
        self.units_first = bool(units_first)

        self.use_mtp = bool(use_mtp)
        self.mtp_weight = float(mtp_weight)
        self.use_spab = bool(use_spab)
        self.spab_buckets = int(spab_buckets)
        self.spab_window = int(spab_window)

        self.gdn_use_chunked = bool(gdn_use_chunked)
        self.initializer_range = float(initializer_range)

        if len(self.block_types) != self.num_hidden_layers:
            raise ValueError(
                f"block_types length ({len(self.block_types)}) != num_hidden_layers ({self.num_hidden_layers})"
            )

    def expected_param_breakdown(self) -> Dict[str, int]:
        d = self.hidden_size
        n_gdn = sum(1 for t in self.block_types if t == "gdn2")
        n_gqa = sum(1 for t in self.block_types if t == "gqa")
        per_gdn = (
            8 * d * d
            + 3 * d * self.gdn_conv_kernel
            + d
            + (d if self.gdn_decay_bias else 0)
        )
        per_gqa = (
            d * (self.num_attention_heads * self.head_dim)
            + 2 * d * (self.num_key_value_heads * self.head_dim)
            + 2 * d * d
            + 2 * self.head_dim
        )
        per_mlp = 3 * d * self.intermediate_size
        breakdown = {
            "emb": self.vocab_size * d,
            "gdn2": n_gdn * per_gdn,
            "gqa": n_gqa * per_gqa,
            "swiglu": self.num_hidden_layers * per_mlp,
            "rmsnorm": (2 * self.num_hidden_layers + 1) * d,
            "attn_res": ((2 * self.num_hidden_layers + 1) * 2 * d) if self.use_attn_res else 0,
            "unet": (2 * d) if self.use_unet and self.num_hidden_layers >= 8 else 0,
            "smear": d if self.use_smear else 0,
            "bigram": (self.bigram_buckets * self.bigram_dim + self.bigram_dim * d) if self.use_bigram else 0,
            "vres": self.num_hidden_layers if self.use_vres else 0,
            "qkgain": (n_gqa * self.num_attention_heads) if self.use_qk_gain else 0,
            "x0": (2 * self.num_hidden_layers) if self.use_x0_lambda else 0,
            "abacus": (self.abacus_max_run * self.abacus_dim + self.abacus_dim * d) if self.use_abacus else 0,
            "cope": (n_gqa * d * self.num_attention_heads) if self.use_cope else 0,
        }
        return breakdown

    def expected_shipped_params(self) -> int:
        return sum(self.expected_param_breakdown().values())


NulzorConfig.register_for_auto_class()

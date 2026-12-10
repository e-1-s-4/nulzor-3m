"""NulzorForCausalLM: HF PreTrainedModel with full stateful cache, HFLM compatibility, and export stripping."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers as _transformers
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

_TF_MAJOR = int(_transformers.__version__.split(".")[0])

from configuration_nulzor import NulzorConfig
from modules.abacus import AbacusEmbedding
from modules.bigram import BigramHash
from modules.gdn2 import GatedDeltaNet2, GDN2State
from modules.gqa import GatedGQA, GQACache
from modules.mtp import MTP2Head
from modules.residuals import AttnResPoint, RMSNorm, rms_norm_fp32
from modules.smear import SmearGate


def compute_doc_ids_and_continue(
    input_ids: torch.Tensor,
    bos_token_id: int,
    eos_token_id: int,
    pad_token_id: int,
    prev_last_token: Optional[torch.Tensor] = None,
    prev_doc_id: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Derives per-position doc_ids (int64) and doc_continue (bool) from packed token stream.
    A new document begins wherever token == bos_token_id (after start or after eos_token_id),
    or right after an eos_token_id boundary.
    """
    B, T = input_ids.shape
    device = input_ids.device

    is_bos = input_ids == bos_token_id
    prev_is_eos = torch.zeros_like(is_bos)
    prev_is_pad = torch.zeros_like(is_bos)
    if prev_last_token is not None:
        prev_is_eos[:, 0] = prev_last_token == eos_token_id
        prev_is_pad[:, 0] = prev_last_token == pad_token_id
    if T > 1:
        prev_is_eos[:, 1:] = input_ids[:, :-1] == eos_token_id
        prev_is_pad[:, 1:] = input_ids[:, :-1] == pad_token_id

    is_new_doc = is_bos | prev_is_eos | (prev_is_pad & (input_ids != pad_token_id))
    if prev_doc_id is None:
        is_new_doc[:, 0] = True
        doc_ids = torch.cumsum(is_new_doc.long(), dim=1) - 1
        doc_continue = ~is_new_doc
        doc_continue[:, 0] = False
    else:
        doc_ids = prev_doc_id.unsqueeze(1) + torch.cumsum(is_new_doc.long(), dim=1)
        doc_continue = ~is_new_doc

    # PAD never continues a document
    doc_continue = doc_continue & (input_ids != pad_token_id)
    return doc_ids, doc_continue


@dataclass
class NulzorStateCache:
    """Full stateful inference cache across all Nulzor-3M components."""

    mixer_states: List[Optional[Union[GDN2State, GQACache]]]
    snapshots: List[torch.Tensor]                 # list of (B, T_cache_or_unused, D) - kept per token for AttnRes?
    # Note: AttnRes at position t only aggregates snapshots AT THE SAME position t across layers!
    # Therefore decode step t needs ZERO historical snapshots from prior time steps!
    smear_prev: Optional[torch.Tensor] = None
    bigram_prev_tok: Optional[torch.Tensor] = None
    abacus_prev_run: Optional[torch.Tensor] = None
    last_token: Optional[torch.Tensor] = None
    last_doc_id: Optional[torch.Tensor] = None
    seen_tokens: int = 0


class SwiGLU(nn.Module):
    def __init__(self, d_model: int = 144, intermediate_size: int = 352):
        super().__init__()
        self.w_gate = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_up = nn.Linear(d_model, intermediate_size, bias=False)
        self.w_down = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class NulzorBlock(nn.Module):
    def __init__(self, config: NulzorConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.block_types[layer_idx]
        d = config.hidden_size

        self.norm_mix = RMSNorm(d, eps=config.rms_norm_eps)
        self.norm_mlp = RMSNorm(d, eps=config.rms_norm_eps)

        if self.layer_type == "gdn2":
            self.mixer = GatedDeltaNet2(
                d_model=d,
                num_heads=config.gdn_num_heads,
                head_dim=config.gdn_head_dim,
                conv_kernel=config.gdn_conv_kernel,
                chunk_size=config.gdn_chunk_size,
                decay_bias=config.gdn_decay_bias,
                rms_norm_eps=config.rms_norm_eps,
                use_chunked=config.gdn_use_chunked,
            )
        else:
            self.mixer = GatedGQA(
                d_model=d,
                num_q_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=config.head_dim,
                rope_dim=config.rope_dim,
                rope_theta=config.rope_theta,
                rms_norm_eps=config.rms_norm_eps,
                use_cope=config.use_cope,
                use_xsa=config.use_xsa,
                use_qk_gain=config.use_qk_gain,
                qk_gain_init=config.qk_gain_init,
                use_spab=config.use_spab,
            )

        self.mlp = SwiGLU(d, config.intermediate_size)


class NulzorPreTrainedModel(PreTrainedModel):
    config_class = NulzorConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _tied_weights_keys = (
        {"lm_head.weight": "model.embed_tokens.weight"}
        if _TF_MAJOR >= 5
        else ["lm_head.weight"]
    )


class NulzorModel(nn.Module):
    def __init__(self, config: NulzorConfig):
        super().__init__()
        self.config = config
        d = config.hidden_size
        L = config.num_hidden_layers

        self.embed_tokens = nn.Embedding(config.vocab_size, d)

        self.bigram = (
            BigramHash(config.bigram_buckets, config.bigram_dim, d)
            if config.use_bigram
            else None
        )
        self.abacus = (
            AbacusEmbedding(
                config.abacus_max_run,
                config.abacus_dim,
                d,
                digit_token_ids=config.digit_token_ids,
                vocab_size=config.vocab_size,
            )
            if config.use_abacus
            else None
        )
        self.smear = SmearGate(d, init_val=config.smear_init) if config.use_smear else None

        self.layers = nn.ModuleList([NulzorBlock(config, i) for i in range(L)])
        self.norm_final = RMSNorm(d, eps=config.rms_norm_eps)

        # 17 AttnRes points (8 mixer + 8 mlp + 1 final)
        if config.use_attn_res:
            self.attn_res = nn.ModuleList([AttnResPoint(d, eps=config.rms_norm_eps) for _ in range(2 * L + 1)])
        else:
            self.attn_res = None

        # U-Net gates: layer 0->6 and layer 1->7
        if config.use_unet and L >= 8:
            self.unet_gates = nn.ParameterList([nn.Parameter(torch.zeros(d)) for _ in range(2)])
        else:
            self.unet_gates = None

        # x0 lambdas: 2 per block
        if config.use_x0_lambda:
            self.x0_lambdas = nn.Parameter(torch.zeros(2 * L))
        else:
            self.register_parameter("x0_lambdas", None)

        # Value residual scalars: 1 per layer
        if config.use_vres:
            self.v_lambdas = nn.Parameter(torch.zeros(L))
        else:
            self.register_parameter("v_lambdas", None)

        # Mapping from GDN2 layer idx to v_lambdas index (0..n_gdn-1), GQA layers to n_gdn..L-1
        self._gdn_v_idx = {}
        self._gqa_v_idx = {}
        n_gdn = sum(1 for lt in config.block_types if lt == "gdn2")
        gdn_counter = 0
        gqa_counter = n_gdn
        for i, lt in enumerate(config.block_types):
            if lt == "gdn2":
                self._gdn_v_idx[i] = gdn_counter
                gdn_counter += 1
            else:
                self._gqa_v_idx[i] = gqa_counter
                gqa_counter += 1

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[NulzorStateCache] = None,
        use_cache: bool = False,
        spab_bias_fn=None,
    ) -> Tuple[torch.Tensor, Optional[NulzorStateCache], torch.Tensor]:
        B, T = input_ids.shape
        if doc_ids is None:
            doc_ids, doc_continue = compute_doc_ids_and_continue(
                input_ids,
                bos_token_id=self.config.bos_token_id,
                eos_token_id=self.config.eos_token_id,
                pad_token_id=self.config.pad_token_id,
                prev_last_token=past_key_values.last_token if past_key_values else None,
                prev_doc_id=past_key_values.last_doc_id if past_key_values else None,
            )
        else:
            doc_continue = torch.ones_like(doc_ids, dtype=torch.bool)
            if past_key_values is not None and past_key_values.last_doc_id is not None:
                doc_continue[:, 0] = doc_ids[:, 0] == past_key_values.last_doc_id
            else:
                doc_continue[:, 0] = False
            if T > 1:
                doc_continue[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]
            doc_continue = doc_continue & (input_ids != self.config.pad_token_id)

        h = self.embed_tokens(input_ids)

        bigram_prev = past_key_values.bigram_prev_tok if past_key_values else None
        if self.bigram is not None:
            bg_emb, bigram_prev = self.bigram(input_ids, doc_continue, prev_token=bigram_prev)
            h = h + bg_emb

        abacus_prev = past_key_values.abacus_prev_run if past_key_values else None
        if self.abacus is not None:
            ab_emb, abacus_prev = self.abacus(input_ids, doc_continue, prev_run=abacus_prev)
            h = h + ab_emb

        smear_prev = past_key_values.smear_prev if past_key_values else None
        if self.smear is not None:
            h, smear_prev = self.smear(h, doc_continue, prev_state=smear_prev)

        # Parameter-free fp32 RMSNorm (DEV-001)
        x0 = rms_norm_fp32(h, weight=None, eps=self.config.rms_norm_eps)
        snapshots: List[torch.Tensor] = [x0]

        new_mixer_states: List[Optional[Union[GDN2State, GQACache]]] = []
        v0: Optional[torch.Tensor] = None
        v3: Optional[torch.Tensor] = None
        y0: Optional[torch.Tensor] = None
        y1: Optional[torch.Tensor] = None

        for l, block in enumerate(self.layers):
            prev_m_state = past_key_values.mixer_states[l] if past_key_values is not None else None

            if self.attn_res is not None:
                h_mix = self.attn_res[2 * l](snapshots)
            else:
                h_mix = snapshots[-1]

            if self.x0_lambdas is not None:
                h_mix = h_mix + self.x0_lambdas[2 * l].to(h_mix.dtype) * x0

            # Compute value residual contribution for this layer
            vres_add = None
            if self.v_lambdas is not None:
                if block.layer_type == "gdn2":
                    idx = self._gdn_v_idx[l]
                    if idx == 0:
                        vres_add = self.v_lambdas[0].to(h_mix.dtype) * x0
                    elif v0 is not None:
                        vres_add = self.v_lambdas[idx].to(h_mix.dtype) * v0
                else:
                    gqa_idx = self._gqa_v_idx[l]
                    if v3 is None and v0 is not None:
                        v0_mean = v0.reshape(B, T, self.config.gdn_num_heads, self.config.gdn_head_dim).mean(dim=-2)
                        if self.config.num_key_value_heads > 1:
                            v0_mean = v0_mean.repeat(1, 1, self.config.num_key_value_heads)
                        vres_add = self.v_lambdas[gqa_idx].to(h_mix.dtype) * v0_mean
                    elif v3 is not None:
                        vres_add = self.v_lambdas[gqa_idx].to(h_mix.dtype) * v3

            normed_mix = block.norm_mix(h_mix)
            if block.layer_type == "gdn2":
                mix_out, v_raw, next_m_state = block.mixer(
                    normed_mix, doc_ids, vres_add=vres_add, state=prev_m_state
                )
                if l == 0:
                    v0 = v_raw
            else:
                mix_out, v_raw, next_m_state = block.mixer(
                    normed_mix,
                    doc_ids,
                    attention_mask=attention_mask,
                    vres_add=vres_add,
                    cache=prev_m_state,
                    spab_bias_fn=spab_bias_fn,
                    input_ids=input_ids,
                )
                if v3 is None:
                    v3 = v_raw

            new_mixer_states.append(next_m_state if use_cache else None)

            u = h_mix + mix_out
            if self.unet_gates is not None:
                if l == 6 and y0 is not None:
                    u = u + torch.sigmoid(self.unet_gates[0].float()).to(u.dtype) * y0
                elif l == 7 and y1 is not None:
                    u = u + torch.sigmoid(self.unet_gates[1].float()).to(u.dtype) * y1

            snapshots.append(u)

            if self.attn_res is not None:
                h_mlp = self.attn_res[2 * l + 1](snapshots)
            else:
                h_mlp = snapshots[-1]

            if self.x0_lambdas is not None:
                h_mlp = h_mlp + self.x0_lambdas[2 * l + 1].to(h_mlp.dtype) * x0

            y = h_mlp + block.mlp(block.norm_mlp(h_mlp))
            if l == 0:
                y0 = y
            elif l == 1:
                y1 = y
            snapshots.append(y)

        if self.attn_res is not None:
            h_final = self.norm_final(self.attn_res[2 * len(self.layers)](snapshots))
        else:
            h_final = self.norm_final(snapshots[-1])

        next_cache = None
        if use_cache:
            prev_seen = past_key_values.seen_tokens if past_key_values is not None else 0
            next_cache = NulzorStateCache(
                mixer_states=new_mixer_states,
                snapshots=[],
                smear_prev=smear_prev,
                bigram_prev_tok=bigram_prev,
                abacus_prev_run=abacus_prev,
                last_token=input_ids[:, -1].detach(),
                last_doc_id=doc_ids[:, -1].detach(),
                seen_tokens=prev_seen + T,
            )

        return h_final, next_cache, doc_ids


class NulzorForCausalLM(NulzorPreTrainedModel, GenerationMixin):
    def __init__(self, config: NulzorConfig):
        super().__init__(config)
        self.model = NulzorModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.mtp_head = (
            MTP2Head(config.hidden_size, softcap=config.logit_softcap, eps=config.rms_norm_eps)
            if config.use_mtp
            else None
        )
        self.spab_table = None  # Attached dynamically during training only (not a shipped parameter)

        self.post_init()
        self._apply_depth_scaling()
        self.tie_weights()
        if getattr(self, "generation_config", None) is not None and hasattr(self.generation_config, "use_mtp"):
            self.generation_config.use_mtp = False

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def tie_weights(self, *args, **kwargs):
        super().tie_weights(*args, **kwargs)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, nn.Linear):
            if module.weight.ndim == 2:
                nn.init.orthogonal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def _apply_depth_scaling(self):
        for l, block in enumerate(self.model.layers):
            scale = 1.0 / math.sqrt(2.0 * (l + 1))
            with torch.no_grad():
                nn.init.orthogonal_(block.mixer.w_o.weight)
                block.mixer.w_o.weight.mul_(scale)
                nn.init.orthogonal_(block.mlp.w_down.weight)
                block.mlp.w_down.weight.mul_(scale)

    def attach_spab(self, spab_bias_fn) -> None:
        self.spab_table = spab_bias_fn

    def detach_training_modules(self) -> None:
        """Strips MTP-2 and SPAB permanently for export (INV-01)."""
        self.mtp_head = None
        self.spab_table = None
        self.config.use_mtp = False
        self.config.use_spab = False
        if getattr(self, "generation_config", None) is not None and hasattr(self.generation_config, "use_mtp"):
            self.generation_config.use_mtp = False
        for block in self.model.layers:
            if hasattr(block.mixer, "spab_scale"):
                block.mixer.spab_scale = None

    def shipped_parameter_manifest(self) -> List[Tuple[str, Tuple[int, ...], int]]:
        """Counts unique shipped parameters (tied weights counted once; MTP/SPAB excluded)."""
        seen_ptrs = set()
        manifest: List[Tuple[str, Tuple[int, ...], int]] = []
        for name, param in self.named_parameters():
            if "mtp_head" in name or "spab" in name:
                continue
            ptr = param.data_ptr()
            if ptr in seen_ptrs:
                continue
            seen_ptrs.add(ptr)
            manifest.append((name, tuple(param.shape), param.numel()))
        return manifest

    def count_shipped_params(self) -> int:
        return sum(n for _, _, n in self.shipped_parameter_manifest())

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        doc_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[NulzorStateCache] = None,
        use_cache: Optional[bool] = None,
        return_dict: Optional[bool] = True,
        **kwargs,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        use_cache = getattr(self.config, "use_cache", True) if use_cache is None else use_cache
        spab_fn = self.spab_table if self.config.use_spab else None

        h_final, next_cache, resolved_doc_ids = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            doc_ids=doc_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            spab_bias_fn=spab_fn,
        )

        logits = self.lm_head(h_final)
        if self.config.logit_softcap > 0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if labels is not None:
            # Strict doc-isolation loss mask (INV-04):
            # Mask next-token CE whenever target is PAD, BOS-after-EOS, or in a different doc than input t.
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            src_docs = resolved_doc_ids[:, :-1]
            tgt_docs = resolved_doc_ids[:, 1:]
            src_toks = input_ids[:, :-1]
            tgt_toks = input_ids[:, 1:]

            bos_after_eos = (src_toks == self.config.eos_token_id) & (tgt_toks == self.config.bos_token_id)
            valid_1 = (
                (shift_labels != -100)
                & (shift_labels != self.config.pad_token_id)
                & (src_docs == tgt_docs)
                & (~bos_after_eos)
            )
            masked_labels = torch.where(valid_1, shift_labels, torch.full_like(shift_labels, -100))
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                masked_labels.view(-1),
                ignore_index=-100,
            )

            if self.mtp_head is not None and self.config.mtp_weight > 0 and input_ids.shape[1] >= 3:
                # Predict x_{t+2} from h_final_t + emb(x_{t+1})
                h_mtp = h_final[:, :-2, :]
                emb_next = self.model.embed_tokens(input_ids[:, 1:-1])
                mtp_logits = self.mtp_head(h_mtp, emb_next, self.lm_head.weight)
                mtp_targets = labels[:, 2:].contiguous()

                d0 = resolved_doc_ids[:, :-2]
                d1 = resolved_doc_ids[:, 1:-1]
                d2 = resolved_doc_ids[:, 2:]
                t1 = input_ids[:, 1:-1]
                t2 = input_ids[:, 2:]
                bos_after_eos_2 = (t1 == self.config.eos_token_id) & (t2 == self.config.bos_token_id)
                valid_2 = (
                    (mtp_targets != -100)
                    & (mtp_targets != self.config.pad_token_id)
                    & (d0 == d1)
                    & (d1 == d2)
                    & (~bos_after_eos_2)
                )
                masked_mtp = torch.where(valid_2, mtp_targets, torch.full_like(mtp_targets, -100))
                if valid_2.any():
                    mtp_loss = F.cross_entropy(
                        mtp_logits.view(-1, mtp_logits.size(-1)),
                        masked_mtp.view(-1),
                        ignore_index=-100,
                    )
                    loss = loss + self.config.mtp_weight * mtp_loss

        if not return_dict:
            output = (logits, next_cache)
            return ((loss,) + output) if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=next_cache,
        )

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values: Optional[NulzorStateCache] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        cache = past_key_values if past_key_values is not None else kwargs.get("cache")
        if cache is not None:
            input_ids = input_ids[:, -1:]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "past_key_values": cache,
            "use_cache": kwargs.get("use_cache", True),
        }

    def _update_model_kwargs_for_generation(
        self,
        outputs,
        model_kwargs: Dict[str, Any],
        is_encoder_decoder: bool = False,
        num_new_tokens: int = 1,
    ) -> Dict[str, Any]:
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder=is_encoder_decoder, num_new_tokens=num_new_tokens
        )
        pkv = getattr(outputs, "past_key_values", None)
        if pkv is not None:
            model_kwargs["past_key_values"] = pkv
            model_kwargs["cache"] = pkv
        return model_kwargs


NulzorForCausalLM.register_for_auto_class("AutoModelForCausalLM")

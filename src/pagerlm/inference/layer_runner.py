"""Zero-Full-Model Single-Layer Forward Runner for Llama / SmolLM2 / Qwen2 / Qwen3.

Executes individual pages directly from raw tensor dicts resident in a PhysicalFrame
without instantiating a full `AutoModelForCausalLM` in memory.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def _linear_f32(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    chunk_rows: int = 4096,
) -> torch.Tensor:
    """Executes AVX2-friendly float32 matmul while capping temporary upcast RAM via row chunking."""
    if weight.dtype == torch.float32:
        b32 = None if bias is None else (bias if bias.dtype == torch.float32 else bias.to(torch.float32))
        return F.linear(x, weight, b32)
    out_features = weight.shape[0]
    if out_features <= chunk_rows:
        w32 = weight.to(torch.float32)
        b32 = None if bias is None else (bias if bias.dtype == torch.float32 else bias.to(torch.float32))
        return F.linear(x, w32, b32)
    chunks = []
    for start in range(0, out_features, chunk_rows):
        end = min(start + chunk_rows, out_features)
        w_sub = weight[start:end].to(torch.float32)
        b_sub = None if bias is None else bias[start:end].to(torch.float32)
        chunks.append(F.linear(x, w_sub, b_sub))
    return torch.cat(chunks, dim=-1)


def _rms_norm_f32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x_f32 = x.to(torch.float32)
    variance = x_f32.pow(2).mean(dim=-1, keepdim=True)
    normed = x_f32 * torch.rsqrt(variance + eps)
    return normed * weight.to(torch.float32)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    expanded = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return expanded.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class SingleLayerRunner:
    """Stateless mathematical executor operating on one PhysicalFrame's tensor dictionary."""

    def __init__(self, hf_config: Dict[str, Any]) -> None:
        self.cfg = hf_config
        self.hidden_size = int(hf_config["hidden_size"])
        self.num_heads = int(hf_config["num_attention_heads"])
        self.num_kv_heads = int(hf_config.get("num_key_value_heads", self.num_heads))
        self.head_dim = int(
            hf_config.get("head_dim") or (self.hidden_size // self.num_heads)
        )
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rms_norm_eps = float(hf_config.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(hf_config.get("rope_theta", 10000.0))
        self.inv_freq = self._build_inv_freq(hf_config)

    def _build_inv_freq(self, hf_config: Dict[str, Any]) -> torch.Tensor:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.int64).to(torch.float32)
                / self.head_dim
            )
        )
        rope_scaling = hf_config.get("rope_scaling")
        if isinstance(rope_scaling, dict):
            rtype = rope_scaling.get("rope_type") or rope_scaling.get("type")
            if rtype == "linear":
                factor = float(rope_scaling.get("factor", 1.0))
                inv_freq = inv_freq / factor
            elif rtype == "llama3":
                factor = float(rope_scaling.get("factor", 8.0))
                low_freq_factor = float(rope_scaling.get("low_freq_factor", 1.0))
                high_freq_factor = float(rope_scaling.get("high_freq_factor", 4.0))
                old_context_len = float(
                    rope_scaling.get("original_max_position_embeddings", 8192)
                )
                low_freq_wavelen = old_context_len / low_freq_factor
                high_freq_wavelen = old_context_len / high_freq_factor
                wavelen = 2 * math.pi / inv_freq
                inv_freq_llama = torch.where(
                    wavelen > low_freq_wavelen, inv_freq / factor, inv_freq
                )
                smooth_factor = (old_context_len / wavelen - low_freq_factor) / (
                    high_freq_factor - low_freq_factor
                )
                smoothed = (
                    1 - smooth_factor
                ) * inv_freq_llama / factor + smooth_factor * inv_freq_llama
                is_medium = ~(wavelen < high_freq_wavelen) & ~(wavelen > low_freq_wavelen)
                inv_freq = torch.where(is_medium, smoothed, inv_freq_llama)
        return inv_freq

    def compute_rope_cos_sin(
        self, position_ids: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, S]
        freqs = torch.einsum(
            "bs,d->bsd", position_ids.to(torch.float32), self.inv_freq
        )
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)

    @torch.inference_mode()
    def run_embed(
        self, input_ids: torch.Tensor, tensors: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        embed_w = tensors["model.embed_tokens.weight"]
        out = F.embedding(input_ids, embed_w)
        return out.to(torch.float32)

    @torch.inference_mode()
    def run_decoder_layer(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        tensors: Dict[str, torch.Tensor],
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        prefix = f"model.layers.{layer_idx}"
        bsz, q_len, _ = hidden_states.shape

        # 1. Pre-Attention RMSNorm
        residual = hidden_states
        normed = _rms_norm_f32(
            hidden_states,
            tensors[f"{prefix}.input_layernorm.weight"],
            self.rms_norm_eps,
        )

        # 2. Q, K, V Projections (supports optional QKV biases for Qwen2)
        q = _linear_f32(
            normed,
            tensors[f"{prefix}.self_attn.q_proj.weight"],
            tensors.get(f"{prefix}.self_attn.q_proj.bias"),
        )
        k = _linear_f32(
            normed,
            tensors[f"{prefix}.self_attn.k_proj.weight"],
            tensors.get(f"{prefix}.self_attn.k_proj.bias"),
        )
        v = _linear_f32(
            normed,
            tensors[f"{prefix}.self_attn.v_proj.weight"],
            tensors.get(f"{prefix}.self_attn.v_proj.bias"),
        )

        q = q.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Optional per-head QK RMSNorm (Qwen3 compatibility)
        if f"{prefix}.self_attn.q_norm.weight" in tensors:
            q = _rms_norm_f32(
                q, tensors[f"{prefix}.self_attn.q_norm.weight"], self.rms_norm_eps
            )
        if f"{prefix}.self_attn.k_norm.weight" in tensors:
            k = _rms_norm_f32(
                k, tensors[f"{prefix}.self_attn.k_norm.weight"], self.rms_norm_eps
            )

        # 3. Rotary Position Embeddings (RoPE)
        cos, sin = self.compute_rope_cos_sin(position_ids)
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)

        # 4. Append to compact fp16 KV-Cache & expand GQA heads
        k_fp16 = k.to(torch.float16)
        v_fp16 = v.to(torch.float16)
        if past_kv is not None:
            k_cache = torch.cat([past_kv[0], k_fp16], dim=2)
            v_cache = torch.cat([past_kv[1], v_fp16], dim=2)
        else:
            k_cache = k_fp16
            v_cache = v_fp16

        k_attn = _repeat_kv(k_cache.to(torch.float32), self.num_kv_groups)
        v_attn = _repeat_kv(v_cache.to(torch.float32), self.num_kv_groups)

        kv_len = k_attn.shape[2]
        if q_len == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, is_causal=False
            )
        elif past_kv is None:
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, is_causal=True
            )
        else:
            causal_mask = torch.ones(
                (q_len, kv_len), dtype=torch.bool, device=q.device
            ).tril(diagonal=kv_len - q_len)
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, is_causal=False
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        attn_proj = _linear_f32(
            attn_out,
            tensors[f"{prefix}.self_attn.o_proj.weight"],
            tensors.get(f"{prefix}.self_attn.o_proj.bias"),
        )
        hidden_states = residual + attn_proj

        # 5. Post-Attention RMSNorm + SwiGLU MLP
        residual = hidden_states
        post_norm = _rms_norm_f32(
            hidden_states,
            tensors[f"{prefix}.post_attention_layernorm.weight"],
            self.rms_norm_eps,
        )
        gate = _linear_f32(
            post_norm,
            tensors[f"{prefix}.mlp.gate_proj.weight"],
            tensors.get(f"{prefix}.mlp.gate_proj.bias"),
        )
        up = _linear_f32(
            post_norm,
            tensors[f"{prefix}.mlp.up_proj.weight"],
            tensors.get(f"{prefix}.mlp.up_proj.bias"),
        )
        mlp_out = _linear_f32(
            F.silu(gate) * up,
            tensors[f"{prefix}.mlp.down_proj.weight"],
            tensors.get(f"{prefix}.mlp.down_proj.bias"),
        )
        hidden_states = residual + mlp_out

        return hidden_states, (k_cache, v_cache)

    @torch.inference_mode()
    def run_norm_and_head(
        self,
        hidden_states: torch.Tensor,
        tensors: Dict[str, torch.Tensor],
        last_token_only: bool = True,
    ) -> torch.Tensor:
        target = hidden_states[:, -1:, :] if last_token_only else hidden_states
        normed = _rms_norm_f32(
            target, tensors["model.norm.weight"], self.rms_norm_eps
        )
        logits = _linear_f32(
            normed,
            tensors["lm_head.weight"],
            tensors.get("lm_head.bias"),
        )
        return logits

"""Minimal Qwen3 model runner with paged KV storage and reference attention."""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from engine.attention_reference import paged_attention_decode_reference

AttentionDecode = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float], torch.Tensor
]


class ModelRunner:
    """Run Qwen3 prefill and decode while owning weights and paged KV pools.

    ``attention_fn`` defaults to the pure-PyTorch reference so the MVP works
    before relying on the Triton backend. A kernel with the same call signature
    can be injected when its pod branch is merged.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        *,
        num_blocks: int,
        page_size: int = 16,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        attention_fn: AttentionDecode = paged_attention_decode_reference,
        model: nn.Module | None = None,
    ) -> None:
        if num_blocks <= 0 or page_size <= 0:
            raise ValueError("num_blocks and page_size must be positive")
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if dtype is None:
            if self.device.type == "cuda":
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
        self.dtype = dtype

        if model is None:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
        self.model = model.to(device=self.device, dtype=self.dtype).eval()
        self.config = self.model.config
        self.transformer = self.model.model
        self.layers = self.transformer.layers
        self.num_layers = self.config.num_hidden_layers
        self.num_q_heads = self.config.num_attention_heads
        self.num_kv_heads = self.config.num_key_value_heads
        self.head_dim = self.config.head_dim
        self.hidden_size = self.config.hidden_size
        self.page_size = page_size
        self.num_blocks = num_blocks
        self.attention_fn = attention_fn

        pool_shape = (num_blocks, page_size, self.num_kv_heads, self.head_dim)
        self.k_pools = [torch.empty(pool_shape, device=self.device, dtype=self.dtype) for _ in self.layers]
        self.v_pools = [torch.empty_like(pool) for pool in self.k_pools]

    def _validate_common(self, input_ids: torch.Tensor, positions: torch.Tensor) -> None:
        if input_ids.device != self.device or positions.device != self.device:
            raise ValueError("input_ids and positions must be on the runner device")
        if input_ids.dtype != torch.int64 or positions.dtype != torch.int64:
            raise ValueError("input_ids and positions must be int64")

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def _apply_rope(
        self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q/k are (tokens-or-sequences, heads, D); cos/sin are (tokens-or-sequences, D).
        cos = cos.to(dtype=q.dtype)[:, None, :]
        sin = sin.to(dtype=q.dtype)[:, None, :]
        return q * cos + self._rotate_half(q) * sin, k * cos + self._rotate_half(k) * sin

    def _project_qkv(
        self,
        layer: nn.Module,
        hidden: torch.Tensor,
        position_ids: torch.Tensor,
        rotary_input: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attention = layer.self_attn
        token_count = hidden.shape[0]
        q = attention.q_proj(hidden).view(token_count, self.num_q_heads, self.head_dim)
        k = attention.k_proj(hidden).view(token_count, self.num_kv_heads, self.head_dim)
        v = attention.v_proj(hidden).view(token_count, self.num_kv_heads, self.head_dim)
        q = attention.q_norm(q)
        k = attention.k_norm(k)
        cos, sin = self.transformer.rotary_emb(rotary_input, position_ids)
        q, k = self._apply_rope(q, k, cos.squeeze(0), sin.squeeze(0))
        return q, k, v

    def _write_kv(self, layer_idx: int, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        if slots.dtype != torch.int64 or slots.ndim != 1 or slots.numel() != k.shape[0]:
            raise ValueError("slot_mapping must be int64 with one flat slot per token")
        block_ids = torch.div(slots, self.page_size, rounding_mode="floor")
        offsets = slots % self.page_size
        self.k_pools[layer_idx][block_ids, offsets] = k
        self.v_pools[layer_idx][block_ids, offsets] = v

    @torch.inference_mode()
    def prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        cu_seqlens: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> torch.Tensor:
        """Prefill packed prompt tokens and return each sequence's last logits."""
        self._validate_common(input_ids, positions)
        total_tokens = input_ids.numel()
        if input_ids.ndim != 1 or positions.shape != input_ids.shape:
            raise ValueError("input_ids and positions must be packed 1D tensors of equal length")
        if cu_seqlens.ndim != 1 or cu_seqlens.dtype != torch.int32 or cu_seqlens.device != self.device:
            raise ValueError("cu_seqlens must be a 1D int32 tensor on the runner device")
        if slot_mapping.device != self.device or slot_mapping.dtype != torch.int64:
            raise ValueError("slot_mapping must be int64 on the runner device")
        if slot_mapping.numel() != total_tokens or cu_seqlens.numel() < 2:
            raise ValueError("slot_mapping must match input tokens and cu_seqlens must describe a batch")
        hidden = self.transformer.embed_tokens(input_ids)
        sequence_lengths = cu_seqlens[1:] - cu_seqlens[:-1]
        sequence_ids = torch.repeat_interleave(
            torch.arange(sequence_lengths.numel(), device=self.device),
            sequence_lengths.to(torch.int64),
            output_size=total_tokens,
        )
        causal = positions[:, None] >= positions[None, :]
        same_sequence = sequence_ids[:, None] == sequence_ids[None, :]
        attention_mask = (causal & same_sequence)[None, None, :, :]
        position_ids = positions.unsqueeze(0)
        rotary_input = hidden.unsqueeze(0)

        for layer_idx, layer in enumerate(self.layers):
            residual = hidden
            normalized = layer.input_layernorm(hidden)
            q, k, v = self._project_qkv(layer, normalized, position_ids, rotary_input)
            self._write_kv(layer_idx, slot_mapping, k, v)

            q_heads = q.permute(1, 0, 2).unsqueeze(0)
            k_heads = k.permute(1, 0, 2).unsqueeze(0).repeat_interleave(
                self.num_q_heads // self.num_kv_heads, dim=1
            )
            v_heads = v.permute(1, 0, 2).unsqueeze(0).repeat_interleave(
                self.num_q_heads // self.num_kv_heads, dim=1
            )
            attended = F.scaled_dot_product_attention(
                q_heads,
                k_heads,
                v_heads,
                attn_mask=attention_mask,
                is_causal=False,
                scale=self.head_dim ** -0.5,
            )
            attended = attended.squeeze(0).transpose(0, 1).reshape(total_tokens, -1)
            hidden = residual + layer.self_attn.o_proj(attended)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden = self.transformer.norm(hidden)
        last_indices = cu_seqlens[1:].to(torch.int64) - 1
        return self.model.lm_head(hidden.index_select(0, last_indices))

    @torch.inference_mode()
    def decode(
        self,
        last_tokens: torch.Tensor,
        positions: torch.Tensor,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> torch.Tensor:
        """Decode one token per sequence and return the next-token logits."""
        self._validate_common(last_tokens, positions)
        if last_tokens.ndim != 1 or positions.shape != last_tokens.shape:
            raise ValueError("last_tokens and positions must be 1D tensors with matching shape")
        if block_tables.device != self.device or block_tables.dtype != torch.int32 or block_tables.ndim != 2:
            raise ValueError("block_tables must be a 2D int32 tensor on the runner device")
        if context_lens.device != self.device or context_lens.dtype != torch.int32 or context_lens.ndim != 1:
            raise ValueError("context_lens must be a 1D int32 tensor on the runner device")
        if slot_mapping.device != self.device or slot_mapping.dtype != torch.int64:
            raise ValueError("slot_mapping must be int64 on the runner device")
        batch_size = last_tokens.numel()
        if context_lens.numel() != batch_size or slot_mapping.numel() != batch_size:
            raise ValueError("decode tensors must contain one item per sequence")

        hidden = self.transformer.embed_tokens(last_tokens)
        position_ids = positions.unsqueeze(1)
        rotary_input = hidden.unsqueeze(1)

        for layer_idx, layer in enumerate(self.layers):
            residual = hidden
            normalized = layer.input_layernorm(hidden)
            q = layer.self_attn.q_proj(normalized).view(batch_size, self.num_q_heads, self.head_dim)
            k = layer.self_attn.k_proj(normalized).view(batch_size, self.num_kv_heads, self.head_dim)
            v = layer.self_attn.v_proj(normalized).view(batch_size, self.num_kv_heads, self.head_dim)
            q = layer.self_attn.q_norm(q)
            k = layer.self_attn.k_norm(k)
            cos, sin = self.transformer.rotary_emb(rotary_input, position_ids)
            q, k = self._apply_rope(q, k, cos.squeeze(1), sin.squeeze(1))
            self._write_kv(layer_idx, slot_mapping, k, v)

            attended = self.attention_fn(
                q,
                self.k_pools[layer_idx],
                self.v_pools[layer_idx],
                block_tables,
                context_lens,
                self.head_dim ** -0.5,
            )
            attended = attended.reshape(batch_size, self.num_q_heads * self.head_dim)
            hidden = residual + layer.self_attn.o_proj(attended)
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden = self.transformer.norm(hidden)
        return self.model.lm_head(hidden)

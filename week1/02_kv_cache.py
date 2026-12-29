"""Week 1, Checkpoint 2: KV-Cached Decoding, Manual Cache, and Your Own Qwen3 Forward.

Part A (end to end, uses Hugging Face internals):
    Split decoding into prefill + single-token decode using `past_key_values`.
    Compare speed against Checkpoint 1. NOTE: this does not test YOUR cache,
    it only shows what a cache buys you.

Part B (your cache, unit tests on random tensors):
    A pre-allocated `StaticKVCache` and a causal GQA attention step that works
    for ANY q_len with ANY amount of cached history. That includes:
        - prefill (q_len > 1, empty cache)
        - single-token decode (q_len == 1)
        - chunked prefill (q_len > 1, NON-empty cache)
        - speculative verification (a small block of k+1 tokens on top of a cache)
    The last two are why the causal mask must be offset by the cache length.

Part C (your cache, real model):
    Write your own Qwen3 forward pass (RMSNorm, per-head Q/K norm, RoPE, GQA,
    SwiGLU) that loads weights from the HF model and uses YOUR StaticKVCache.
    It must reproduce HF logits and HF greedy tokens. This is the seed of the
    Week 2 model runner, so everything downstream depends on it.

Correctness policy: exact-match gates run in float32. In bfloat16/float16 we
only report how far we are from the reference.
"""

import argparse
import gc
import math
from typing import List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def resolve_half_dtype(choice: str) -> torch.dtype:
    """Pick bfloat16 on Ampere+ GPUs, or float16 on GPUs without native bf16 (e.g. Colab T4)."""
    if choice == "bf16":
        return torch.bfloat16
    if choice == "fp16":
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    print("[INFO] GPU does not support native bfloat16 (e.g. Colab T4); using float16 instead.")
    return torch.float16


def _resolve_pad_token_id(model: AutoModelForCausalLM) -> int:
    eos = model.config.eos_token_id
    return eos[0] if isinstance(eos, list) else eos


# =============================================================================
# Part A: End-to-End KV-Cached Generation Loop
# =============================================================================

@torch.inference_mode()
def cached_greedy_generate(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[torch.Tensor, float, float, List[float]]:
    """Run greedy decoding with KV caching split into prefill + decode steps.

    Always produces exactly `max_new_tokens` tokens (no early stop at EOS).

    Args:
        model: Loaded causal LM on GPU.
        input_ids: Tensor of shape (1, prompt_len).
        max_new_tokens: Number of new tokens to generate.

    Returns:
        generated_ids: Tensor of shape (1, prompt_len + max_new_tokens).
        ttft_ms: Time-to-first-token in milliseconds (prefill pass).
        decode_ms: Total decode time in milliseconds for the remaining tokens.
        step_ms: Per-step latency in ms, length `max_new_tokens`.
    """
    # TODO A1 (Prefill):
    # Run ONE forward pass on the full `input_ids` with `use_cache=True`.
    # Save `past_key_values = outputs.past_key_values` and grab the first
    # predicted token via argmax on `outputs.logits[:, -1, :]`.
    # Time this pass as `ttft_ms`.
    #
    # TODO A2 (Decode loop):
    # For the remaining `max_new_tokens - 1` steps:
    #   - Feed ONLY the single most recent token `next_token` (shape (1, 1))
    #     along with `past_key_values=past_key_values` and `use_cache=True`.
    #   - Update `past_key_values = outputs.past_key_values`.
    #   - Take the next greedy token and append it.
    # Time every step with a cuda Event pair (same pattern as 01_baseline.py)
    # and synchronize ONCE at the end. `decode_ms` is the sum of steps 1..N-1.
    cur_ids = input_ids
    step_events = []

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    outputs = model(input_ids=cur_ids, use_cache=True)
    end.record()
    step_events.append((start, end))
    past_key_values = outputs.past_key_values
    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    cur_ids = torch.cat((cur_ids, next_token), dim=-1)

    for _ in range(max_new_tokens - 1):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        outputs = model(
            input_ids=next_token,
            past_key_values=past_key_values,
            use_cache=True,
        )
        end.record()
        step_events.append((start, end))
        past_key_values = outputs.past_key_values
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        cur_ids = torch.cat((cur_ids, next_token), dim=-1)

    torch.cuda.synchronize()
    step_ms = [start.elapsed_time(end) for start, end in step_events]
    return cur_ids, step_ms[0], sum(step_ms[1:]), step_ms


# =============================================================================
# Part B: Pure-PyTorch Pre-Allocated KV Cache + GQA Attention
# =============================================================================

class StaticKVCache:
    """Pre-allocated contiguous KV buffer for a single transformer layer.

    Layout:
        k_cache, v_cache: (batch_size, num_kv_heads, max_seq_len, head_dim)

    (Week 2 replaces this with fixed-size blocks addressed through a block
    table. See INTERFACES.md. Notice how much of the logic below only cares
    about "where do the old keys live", not about attention math.)
    """

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        self.max_seq_len = max_seq_len
        self.seq_len = 0
        # TODO B1:
        # Pre-allocate `self.k_cache` and `self.v_cache` as zero tensors of shape
        # (batch_size, num_kv_heads, max_seq_len, head_dim) on `device` with `dtype`.
        shape = (batch_size, num_kv_heads, max_seq_len, head_dim)
        self.k_cache = torch.zeros(shape, device=device, dtype=dtype)
        self.v_cache = torch.zeros(shape, device=device, dtype=dtype)

    def update(
        self, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write new K/V tokens into the pre-allocated buffer and return active slices.

        Args:
            k_new: (batch_size, num_kv_heads, new_tokens, head_dim)
            v_new: (batch_size, num_kv_heads, new_tokens, head_dim)

        Returns:
            k_all, v_all: Views covering positions [0 : self.seq_len] after insertion.
        """
        # TODO B2:
        # 1. Check that `self.seq_len + new_tokens <= self.max_seq_len`.
        # 2. Copy `k_new` and `v_new` in-place into the next free slice along dim=2.
        # 3. Advance `self.seq_len`.
        # 4. Return slices `self.k_cache[:, :, :self.seq_len, :]` and `self.v_cache[:, :, :self.seq_len, :]`.
        assert k_new.shape == v_new.shape, "New K and V shapes must match."
        new_tokens = k_new.shape[2]
        end = self.seq_len + new_tokens
        if end > self.max_seq_len:
            raise ValueError(f"KV cache overflow: requested {end}, capacity is {self.max_seq_len}.")
        self.k_cache[:, :, self.seq_len:end, :].copy_(k_new)
        self.v_cache[:, :, self.seq_len:end, :].copy_(v_new)
        self.seq_len = end
        return self.k_cache[:, :, :end, :], self.v_cache[:, :, :end, :]


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """REFERENCE ONLY: expand KV heads to match query heads (copies memory).

    Args:
        x: Tensor of shape (batch, num_kv_heads, seq_len, head_dim).
        n_rep: Number of query heads per KV head (num_q_heads // num_kv_heads).

    Returns:
        Tensor of shape (batch, num_kv_heads * n_rep, seq_len, head_dim).

    This is what many tutorials do, and it is the wrong habit for decode:
    decode is limited by how many bytes you read from memory, and this makes
    n_rep copies of the whole cache. `gqa_attention_step` should NOT call it.
    It exists so you can sanity check your grouped implementation against it.
    """
    if n_rep == 1:
        return x
    # TODO B3 (short):
    # `x[:, :, None].expand(b, kv, n_rep, s, d).reshape(b, kv * n_rep, s, d)`
    b, kv, s, d = x.shape
    return x[:, :, None].expand(b, kv, n_rep, s, d).reshape(b, kv * n_rep, s, d)


def gqa_attention_step(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    cache: StaticKVCache,
) -> torch.Tensor:
    """One causal GQA attention step for ANY q_len on top of ANY cache length.

    Args:
        q:     (batch, num_q_heads, q_len, head_dim)
        k_new: (batch, num_kv_heads, q_len, head_dim)
        v_new: (batch, num_kv_heads, q_len, head_dim)
        cache: StaticKVCache holding previous tokens.

    Returns:
        out:   (batch, num_q_heads, q_len, head_dim)
    """
    # TODO B4:
    # 1. `past_len = cache.seq_len` BEFORE the update. Then update the cache with
    #    (k_new, v_new) to get (k_all, v_all) of length total = past_len + q_len.
    #
    # 2. Do NOT copy K/V n_rep times. Instead group the queries:
    #      q_g = q.view(b, num_kv_heads, n_rep, q_len, head_dim)
    #    Query head h uses KV head h // n_rep, so heads 0..n_rep-1 share KV head 0, etc.
    #    Then scores = einsum("bgrqd,bgkd->bgrqk", q_g, k_all) * head_dim ** -0.5
    #    (K is read once per KV head, which is exactly what your Triton kernel will do.)
    #
    # 3. Causal mask, OFFSET by past_len. Query i sits at absolute position
    #    past_len + i, so it may attend to keys 0 .. past_len + i:
    #      mask = torch.tril(torch.ones(q_len, total, dtype=torch.bool, device=q.device),
    #                        diagonal=past_len)
    #      scores = scores.masked_fill(~mask, float("-inf"))
    #    For q_len == 1 this mask is all True (decode sees everything).
    #    A mask that only handles "empty cache" (diagonal=0) is the classic bug:
    #    it silently breaks chunked prefill and speculative verification.
    #
    # 4. Softmax over the key dim in float32, cast back to q.dtype, then
    #      out = einsum("bgrqk,bgkd->bgrqd", probs, v_all)
    #    and reshape to (b, num_q_heads, q_len, head_dim).
    batch, num_q_heads, q_len, head_dim = q.shape
    num_kv_heads = k_new.shape[1]
    n_rep = num_q_heads // num_kv_heads
    past_len = cache.seq_len
    k_all, v_all = cache.update(k_new, v_new)
    total_len = k_all.shape[2]

    q_grouped = q.reshape(batch, num_kv_heads, n_rep, q_len, head_dim)
    scores = torch.einsum("bgrqd,bgkd->bgrqk", q_grouped, k_all) * (head_dim ** -0.5)
    mask = torch.tril(
        torch.ones(q_len, total_len, dtype=torch.bool, device=q.device),
        diagonal=past_len,
    )
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(dtype=q.dtype)
    out = torch.einsum("bgrqk,bgkd->bgrqd", probs, v_all)
    return out.reshape(batch, num_q_heads, q_len, head_dim)


def _reference_full_attention(q_full, k_full, v_full):
    """Full causal attention over the whole sequence, via SDPA + repeat_interleave."""
    n_rep = q_full.shape[1] // k_full.shape[1]
    k_ref = k_full.repeat_interleave(n_rep, dim=1)
    v_ref = v_full.repeat_interleave(n_rep, dim=1)
    return F.scaled_dot_product_attention(q_full, k_ref, v_ref, is_causal=True)


def _run_chunks(q_full, k_full, v_full, chunk_sizes, head_dim, max_seq_len=64):
    """Feed the sequence through gqa_attention_step in the given chunk sizes."""
    batch, _, total_len, _ = q_full.shape
    assert sum(chunk_sizes) == total_len
    cache = StaticKVCache(
        batch, k_full.shape[1], max_seq_len=max_seq_len, head_dim=head_dim,
        device=q_full.device, dtype=q_full.dtype,
    )
    outs, pos = [], 0
    for c in chunk_sizes:
        outs.append(gqa_attention_step(
            q_full[:, :, pos:pos + c],
            k_full[:, :, pos:pos + c],
            v_full[:, :, pos:pos + c],
            cache,
        ))
        pos += c
    return torch.cat(outs, dim=2)


def test_part_b() -> None:
    """Cache + GQA must match full causal attention for every chunking pattern."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32  # exact-match gate, so float32

    batch_size, num_q_heads, num_kv_heads = 2, 16, 8  # Qwen3-0.6B head counts (2:1 GQA)
    prompt_len, decode_steps = 12, 8
    total_len = prompt_len + decode_steps

    # head_dim 64 and 128: Qwen3 uses 128, and a hard-coded 64 hides shape bugs.
    for head_dim in (64, 128):
        q_full = torch.randn(batch_size, num_q_heads, total_len, head_dim, device=device, dtype=dtype)
        k_full = torch.randn(batch_size, num_kv_heads, total_len, head_dim, device=device, dtype=dtype)
        v_full = torch.randn(batch_size, num_kv_heads, total_len, head_dim, device=device, dtype=dtype)
        out_ref = _reference_full_attention(q_full, k_full, v_full)

        patterns = {
            "prefill + 1-token decode": [prompt_len] + [1] * decode_steps,
            "chunked prefill (7, 5) + decode": [7, 5] + [1] * decode_steps,
            "prefill + verify block of 3 + decode": [prompt_len, 3] + [1] * (decode_steps - 3),
            "all single tokens": [1] * total_len,
            "ragged chunks": [5, 1, 4, 2, 3, 1, 4],
        }
        for name, chunks in patterns.items():
            out = _run_chunks(q_full, k_full, v_full, chunks, head_dim)
            max_diff = (out - out_ref).abs().max().item()
            assert torch.allclose(out, out_ref, atol=1e-5, rtol=1e-4), (
                f"Part B mismatch (head_dim={head_dim}, {name})! Max abs diff: {max_diff:.6e}"
            )
        print(f"[PASS] Part B: head_dim={head_dim}, all {len(patterns)} chunking patterns match reference.")

    # Cache overflow must be caught, not silently wrapped.
    cache = StaticKVCache(1, 2, max_seq_len=4, head_dim=8, device=device, dtype=dtype)
    kv = torch.randn(1, 2, 5, 8, device=device, dtype=dtype)
    try:
        cache.update(kv, kv)
    except (AssertionError, ValueError, RuntimeError):
        print("[PASS] Part B: overflow past max_seq_len is rejected.")
    else:
        raise AssertionError("StaticKVCache.update must reject writes past max_seq_len")


# =============================================================================
# Part C: Your own Qwen3 forward pass using YOUR cache
# =============================================================================
#
# Qwen3 decoder layer, in order (all shapes for one sequence, b = batch):
#
#   h = x
#   x = RMSNorm(x; input_layernorm.weight)
#   q = q_proj(x).view(b, s, n_q_heads, head_dim)      # no bias
#   k = k_proj(x).view(b, s, n_kv_heads, head_dim)
#   v = v_proj(x).view(b, s, n_kv_heads, head_dim)
#   q = RMSNorm(q; q_norm.weight)  # normalizes over head_dim, per head. Qwen3 specific!
#   k = RMSNorm(k; k_norm.weight)
#   (transpose to (b, heads, s, head_dim))
#   q, k = RoPE(q, k, positions)   # applied AFTER the q/k norm
#   attn = gqa_attention_step(q, k, v, cache[layer])
#   x = h + o_proj(attn.transpose(1, 2).reshape(b, s, n_q_heads * head_dim))
#   h = x
#   x = RMSNorm(x; post_attention_layernorm.weight)
#   x = h + down_proj(silu(gate_proj(x)) * up_proj(x))          # SwiGLU
#
# Model: embed_tokens -> N layers -> RMSNorm(model.norm) -> lm_head.
# For 0.6B the lm_head weight is tied to embed_tokens (check config.tie_word_embeddings).
# Read config.head_dim from the config: Qwen3 sets it explicitly and it is NOT
# necessarily hidden_size // num_heads.
# HF weight names look like: model.layers.{i}.self_attn.q_proj.weight, ...
# Get them with `{k: v for k, v in hf_model.state_dict().items()}`.
# (Week 2 loads straight from the .safetensors files instead. Same names.)

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim. Compute in float32, cast back to x.dtype, THEN scale by weight."""
    # TODO C1: y = x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps), then * weight.
    x_fp32 = x.float()
    variance = x_fp32.square().mean(dim=-1, keepdim=True)
    normalized = (x_fp32 * torch.rsqrt(variance + eps)).to(dtype=x.dtype)
    return normalized * weight


def build_rope_tables(
    head_dim: int, max_pos: int, theta: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cos, sin of shape (max_pos, head_dim), HF 'rotate_half' convention."""
    # TODO C2:
    #   inv_freq = 1.0 / theta ** (arange(0, head_dim, 2).float() / head_dim)   # (head_dim/2,)
    #   freqs = outer(arange(max_pos).float(), inv_freq)                         # (max_pos, head_dim/2)
    #   emb = cat([freqs, freqs], dim=-1)                                        # (max_pos, head_dim)
    #   return emb.cos(), emb.sin()
    # `theta`: older transformers expose `config.rope_theta`; recent ones (5.x)
    # keep it in `config.rope_parameters["rope_theta"]`. Print the config and
    # read it from whichever exists.
    inv_freq = 1.0 / theta ** (
        torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    )
    positions = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor
) -> torch.Tensor:
    """x: (b, heads, s, head_dim). positions: (s,) ABSOLUTE positions of these tokens."""
    # TODO C3:
    #   c = cos[positions].to(x.dtype)[None, None]  # (1, 1, s, head_dim), same for sin
    #   rotate_half(x) = cat([-x[..., d/2:], x[..., :d/2]], dim=-1)
    #   return x * c + rotate_half(x) * s
    # Cast `cos`/`sin` to `x.dtype` so half-precision runs (bf16/fp16) do not silently
    # upcast or hit dtype mismatches against half-precision caches.
    # The decode step must pass positions = [cache.seq_len], NOT [0]. Forgetting
    # this is the most common bug: outputs look plausible but drift from HF.
    c = cos[positions].to(dtype=x.dtype)[None, None, :, :]
    s = sin[positions].to(dtype=x.dtype)[None, None, :, :]
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * c + rotated * s


class MyQwen3:
    """Minimal Qwen3 forward pass built from raw tensors and StaticKVCache."""

    def __init__(self, hf_model: AutoModelForCausalLM, max_seq_len: int) -> None:
        cfg = hf_model.config
        self.cfg = cfg
        self.max_seq_len = max_seq_len
        self.device = next(hf_model.parameters()).device
        self.dtype = next(hf_model.parameters()).dtype
        self.sd = hf_model.state_dict()
        self.n_layers = cfg.num_hidden_layers
        self.n_q = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.rms_norm_eps
        # TODO C4: build rope tables once: self.cos, self.sin = build_rope_tables(...)
        rope_parameters = getattr(cfg, "rope_parameters", None) or {}
        theta = rope_parameters.get("rope_theta", getattr(cfg, "rope_theta", 10000.0))
        self.cos, self.sin = build_rope_tables(self.head_dim, max_seq_len, theta, self.device)

    def new_caches(self, batch_size: int) -> List[StaticKVCache]:
        # TODO C5: one StaticKVCache per layer.
        return [
            StaticKVCache(
                batch_size, self.n_kv, self.max_seq_len, self.head_dim,
                self.device, self.dtype,
            )
            for _ in range(self.n_layers)
        ]

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, caches: List[StaticKVCache]) -> torch.Tensor:
        """input_ids: (b, s). Returns logits (b, s, vocab). Positions come from the cache length."""
        # TODO C6: implement the layer recipe from the comment block above.
        # Tip: write it for ONE layer first, check layer-0 output against
        # hf_model.model.layers[0] with hooks, then loop.
        batch, q_len = input_ids.shape
        past_len = caches[0].seq_len
        positions = torch.arange(past_len, past_len + q_len, device=input_ids.device)
        x = F.embedding(input_ids, self.sd["model.embed_tokens.weight"])

        for layer_idx, cache in enumerate(caches):
            prefix = f"model.layers.{layer_idx}."

            def weight(name: str) -> torch.Tensor:
                return self.sd[prefix + name]

            residual = x
            h = rms_norm(x, weight("input_layernorm.weight"), self.eps)
            q = F.linear(h, weight("self_attn.q_proj.weight"))
            k = F.linear(h, weight("self_attn.k_proj.weight"))
            v = F.linear(h, weight("self_attn.v_proj.weight"))
            q = q.view(batch, q_len, self.n_q, self.head_dim).transpose(1, 2)
            k = k.view(batch, q_len, self.n_kv, self.head_dim).transpose(1, 2)
            v = v.view(batch, q_len, self.n_kv, self.head_dim).transpose(1, 2)
            q = rms_norm(q, weight("self_attn.q_norm.weight"), self.eps)
            k = rms_norm(k, weight("self_attn.k_norm.weight"), self.eps)
            q = apply_rope(q, self.cos, self.sin, positions)
            k = apply_rope(k, self.cos, self.sin, positions)
            attn = gqa_attention_step(q, k, v, cache)
            attn = attn.transpose(1, 2).contiguous().view(batch, q_len, self.n_q * self.head_dim)
            x = residual + F.linear(attn, weight("self_attn.o_proj.weight"))

            residual = x
            h = rms_norm(x, weight("post_attention_layernorm.weight"), self.eps)
            gate = F.linear(h, weight("mlp.gate_proj.weight"))
            up = F.linear(h, weight("mlp.up_proj.weight"))
            mlp = F.silu(gate) * up
            x = residual + F.linear(mlp, weight("mlp.down_proj.weight"))

        x = rms_norm(x, self.sd["model.norm.weight"], self.eps)
        lm_head_weight = self.sd.get("lm_head.weight", self.sd["model.embed_tokens.weight"])
        return F.linear(x, lm_head_weight)

    @torch.inference_mode()
    def greedy_generate(self, input_ids: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        # TODO C7: new_caches, one prefill forward, then 1-token decode forwards. Greedy argmax.
        caches = self.new_caches(input_ids.shape[0])
        generated = input_ids
        logits = self.forward(input_ids, caches)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat((generated, next_token), dim=-1)
        for _ in range(max_new_tokens - 1):
            logits = self.forward(next_token, caches)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            generated = torch.cat((generated, next_token), dim=-1)
        return generated


@torch.inference_mode()
def test_part_c(model_name: str, tokenizer, device: torch.device) -> None:
    """Your Qwen3 must match HF: logits close, and greedy tokens identical (float32)."""
    hf = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32).to(device).eval()
    mine = MyQwen3(hf, max_seq_len=256)

    ids = make_prompt_ids(tokenizer, 40, device)
    ref_logits = hf(ids).logits
    my_logits = mine.forward(ids, mine.new_caches(1))
    max_diff = (ref_logits - my_logits).abs().max().item()
    assert torch.allclose(ref_logits, my_logits, atol=1e-3, rtol=1e-3), (
        f"Part C logits mismatch (prefill)! max abs diff {max_diff:.4e}"
    )
    print(f"[PASS] Part C: prefill logits match HF (max diff {max_diff:.2e}).")

    n_new = 24
    hf_out = hf.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=n_new,
        min_new_tokens=n_new,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=_resolve_pad_token_id(hf),
    )
    my_out = mine.greedy_generate(ids, n_new)
    assert torch.equal(hf_out, my_out), (
        f"Part C token mismatch!\nHF:   {hf_out[0, -n_new:].tolist()}\nMine: {my_out[0, -n_new:].tolist()}"
    )
    print("[PASS] Part C: float32 greedy tokens match HF exactly using YOUR cache.")


def make_prompt_ids(tokenizer, target_len: int, device: torch.device) -> torch.Tensor:
    seed_text = (
        "Explain how GPU memory bandwidth bottlenecks autoregressive LLM decoding. "
    )
    ids = tokenizer.encode(seed_text, add_special_tokens=False)
    repeats = (target_len // len(ids)) + 1
    return torch.tensor([(ids * repeats)[:target_len]], dtype=torch.long, device=device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--prompt-lens", type=int, nargs="+", default=[64, 256, 1024, 2048, 4096])
    parser.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16"],
        default="auto",
        help="Benchmark dtype (auto picks bf16 if supported, else fp16 for GPUs like Colab T4).",
    )
    parser.add_argument(
        "--only-part-b",
        action="store_true",
        help="Run only the Part B unit tests (works on CPU).",
    )
    parser.add_argument("--skip-part-c", action="store_true", help="Skip the Part C model test.")
    args = parser.parse_args()

    if not args.only_part_b and args.max_new_tokens < 2:
        parser.error("--max-new-tokens must be >= 2 to measure decode throughput.")

    # Part B unit tests are pure tensor math, so they are allowed to run on CPU.
    test_part_b()
    if args.only_part_b:
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU required for Part A benchmarks and Part C (use Colab T4 or Linux/WSL2 GPU)."
        )

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    if not args.skip_part_c:
        print()
        test_part_c(args.model, tokenizer, device)
        gc.collect()
        torch.cuda.empty_cache()

    # Exact correctness gate for Part A: run in float32 and free VRAM before loading half precision.
    print(f"\nLoading {args.model} in float32 for the Part A exact correctness gate...")
    model32 = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    warmup_ids = make_prompt_ids(tokenizer, 32, device)
    hf_out = model32.generate(
        warmup_ids,
        attention_mask=torch.ones_like(warmup_ids),
        max_new_tokens=16,
        min_new_tokens=16,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=_resolve_pad_token_id(model32),
        use_cache=True,
    )
    ours_out, _, _, _ = cached_greedy_generate(model32, warmup_ids, max_new_tokens=16)
    assert torch.equal(ours_out, hf_out), "Part A output does not match Hugging Face (float32)!"
    print("[PASS] Part A: cached loop matches Hugging Face greedy decoding exactly (float32).")
    del model32
    gc.collect()
    torch.cuda.empty_cache()

    # Benchmark in half precision (bf16 on Ampere+, fp16 on T4).
    dtype = resolve_half_dtype(args.dtype)
    print(f"\nLoading {args.model} on {torch.cuda.get_device_name(0)} ({dtype})...")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device).eval()

    print(f"\n--- KV-Cached Baseline ({dtype}) ---")
    print(f"{'Prompt Len':>10} | {'New Toks':>8} | {'TTFT (ms)':>10} | {'Decode (tok/s)':>14}")
    print("-" * 52)

    for plen in args.prompt_lens:
        input_ids = make_prompt_ids(tokenizer, plen, device)
        cached_greedy_generate(model, input_ids, 2)  # warmup at this length
        _, ttft_ms, decode_ms, _ = cached_greedy_generate(model, input_ids, args.max_new_tokens)
        decode_tokens = args.max_new_tokens - 1
        tok_per_sec = decode_tokens / (decode_ms / 1000.0) if decode_ms > 0 else float("nan")
        print(f"{plen:>10} | {args.max_new_tokens:>8} | {ttft_ms:>10.2f} | {tok_per_sec:>14.2f}")


if __name__ == "__main__":
    main()

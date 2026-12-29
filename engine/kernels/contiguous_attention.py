"""Triton implementation of single-token contiguous GQA decode attention."""

import torch
import triton
import triton.language as tl


@triton.jit
def _contiguous_attention_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    context_lens_ptr,
    output_ptr,
    stride_q_seq,
    stride_q_head,
    stride_q_dim,
    stride_cache_seq,
    stride_cache_head,
    stride_cache_token,
    stride_cache_dim,
    stride_output_seq,
    stride_output_head,
    stride_output_dim,
    scale,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    q_head = tl.program_id(1)
    kv_head = q_head // (num_q_heads // num_kv_heads)
    context_len = tl.load(context_lens_ptr + seq_idx).to(tl.int32)

    d = tl.arange(0, BLOCK_D)
    q = tl.load(
        q_ptr + seq_idx * stride_q_seq + q_head * stride_q_head + d * stride_q_dim,
        mask=d < head_dim,
        other=0.0,
    ).to(tl.float32)
    token_offsets = tl.arange(0, BLOCK_N)
    running_max = -float("inf")
    running_sum = 0.0
    running_output = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for token_start in range(0, context_len, BLOCK_N):
        positions = token_start + token_offsets
        token_mask = positions < context_len
        kv_offsets = (
            seq_idx * stride_cache_seq
            + kv_head * stride_cache_head
            + positions[:, None] * stride_cache_token
            + d[None, :] * stride_cache_dim
        )
        tile_mask = token_mask[:, None] & (d[None, :] < head_dim)
        keys = tl.load(k_ptr + kv_offsets, mask=tile_mask, other=0.0).to(tl.float32)
        values = tl.load(v_ptr + kv_offsets, mask=tile_mask, other=0.0).to(tl.float32)

        scores = tl.sum(keys * q[None, :], axis=1) * scale
        scores = tl.where(token_mask, scores, -float("inf"))
        tile_max = tl.max(scores, axis=0)
        weights = tl.exp(scores - tile_max)
        tile_sum = tl.sum(weights, axis=0)
        tile_output = tl.sum(values * weights[:, None], axis=0)

        new_max = tl.maximum(running_max, tile_max)
        old_scale = tl.exp(running_max - new_max)
        tile_scale = tl.exp(tile_max - new_max)
        running_sum = running_sum * old_scale + tile_sum * tile_scale
        running_output = running_output * old_scale + tile_output * tile_scale
        running_max = new_max

    output = running_output / running_sum
    tl.store(
        output_ptr + seq_idx * stride_output_seq + q_head * stride_output_head + d * stride_output_dim,
        output,
        mask=d < head_dim,
    )


def contiguous_attention_decode_triton(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    *,
    block_n: int = 32,
) -> torch.Tensor:
    """Run one Triton program per sequence/query head over contiguous KV."""
    if block_n <= 0 or block_n & (block_n - 1):
        raise ValueError("block_n must be a positive power of two")
    if any(not tensor.is_cuda for tensor in (q, k_cache, v_cache, context_lens)):
        raise ValueError("all contiguous attention inputs must be CUDA tensors")
    if q.ndim != 3:
        raise ValueError("q must have shape (num_seqs, num_q_heads, head_dim)")
    if (
        k_cache.ndim != 4
        or v_cache.shape != k_cache.shape
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
    ):
        raise ValueError("K/V caches must have the same contiguous rank-4 shape")
    if context_lens.ndim != 1 or context_lens.dtype != torch.int32 or not context_lens.is_contiguous():
        raise ValueError("context_lens must be contiguous int32 with rank 1")

    num_seqs, num_q_heads, head_dim = q.shape
    cache_seqs, num_kv_heads, max_context, cache_head_dim = k_cache.shape
    if q.dtype != k_cache.dtype or v_cache.dtype != k_cache.dtype:
        raise ValueError("q, k_cache, and v_cache must have the same dtype")
    if cache_seqs != num_seqs or context_lens.numel() != num_seqs:
        raise ValueError("q, KV caches, and context_lens must have matching sequence counts")
    if cache_head_dim != head_dim:
        raise ValueError("q and KV caches must have the same head_dim")
    if num_q_heads == 0 or num_kv_heads == 0 or num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if max_context == 0:
        raise ValueError("max_context must be positive")

    output = torch.empty_like(q)
    _contiguous_attention_decode_kernel[(num_seqs, num_q_heads)](
        q,
        k_cache,
        v_cache,
        context_lens,
        output,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        k_cache.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        scale,
        num_q_heads,
        num_kv_heads,
        head_dim,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(head_dim),
    )
    return output


def contiguous_attention_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Drop-in Triton entry point with the reference function's signature."""
    return contiguous_attention_decode_triton(q, k_cache, v_cache, context_lens, scale)

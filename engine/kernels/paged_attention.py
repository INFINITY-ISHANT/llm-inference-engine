"""Triton implementation of single-token paged GQA decode attention."""

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attention_decode_kernel(
    q_ptr,
    k_pool_ptr,
    v_pool_ptr,
    block_tables_ptr,
    context_lens_ptr,
    output_ptr,
    stride_q_seq,
    stride_q_head,
    stride_q_dim,
    stride_pool_block,
    stride_pool_page_token,
    stride_pool_head,
    stride_pool_dim,
    stride_bt_seq,
    stride_output_seq,
    stride_output_head,
    stride_output_dim,
    scale,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    max_blocks_per_seq: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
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
        logical_pages = positions // PAGE_SIZE
        logical_pages = tl.minimum(logical_pages, max_blocks_per_seq - 1)
        physical_pages = tl.load(
            block_tables_ptr + seq_idx * stride_bt_seq + logical_pages,
            mask=token_mask,
            other=0,
        ).to(tl.int64)
        page_offsets = positions % PAGE_SIZE

        kv_offsets = (
            physical_pages[:, None] * stride_pool_block
            + page_offsets[:, None] * stride_pool_page_token
            + kv_head * stride_pool_head
            + d[None, :] * stride_pool_dim
        )
        tile_mask = token_mask[:, None] & (d[None, :] < head_dim)
        keys = tl.load(k_pool_ptr + kv_offsets, mask=tile_mask, other=0.0).to(tl.float32)
        values = tl.load(v_pool_ptr + kv_offsets, mask=tile_mask, other=0.0).to(tl.float32)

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

    result = running_output / running_sum
    tl.store(
        output_ptr + seq_idx * stride_output_seq + q_head * stride_output_head + d * stride_output_dim,
        result,
        mask=d < head_dim,
    )


def paged_attention_decode_triton(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    *,
    block_n: int = 32,
) -> torch.Tensor:
    """Run one Triton program per sequence/query head for paged GQA decode.

    The signature and layout match ``INTERFACES.md``. K/V for the new token
    must already be present in the pools, and ``context_lens`` must include it.
    """
    if block_n <= 0 or block_n & (block_n - 1):
        raise ValueError("block_n must be a positive power of two")
    if not q.is_cuda:
        raise ValueError("q must be a CUDA tensor")
    if any(not tensor.is_cuda for tensor in (k_pool, v_pool, block_tables, context_lens)):
        raise ValueError("all paged attention inputs must be CUDA tensors")
    if q.ndim != 3:
        raise ValueError("q must have shape (num_seqs, num_q_heads, head_dim)")
    if (
        k_pool.ndim != 4
        or v_pool.shape != k_pool.shape
        or not k_pool.is_contiguous()
        or not v_pool.is_contiguous()
    ):
        raise ValueError("K/V pools must have the same contiguous rank-4 shape")
    if block_tables.ndim != 2 or not block_tables.is_contiguous() or block_tables.dtype != torch.int32:
        raise ValueError("block_tables must be contiguous int32 with rank 2")
    if context_lens.ndim != 1 or context_lens.dtype != torch.int32 or not context_lens.is_contiguous():
        raise ValueError("context_lens must be contiguous int32 with rank 1")

    num_seqs, num_q_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, pool_head_dim = k_pool.shape
    if q.dtype != k_pool.dtype or v_pool.dtype != k_pool.dtype:
        raise ValueError("q, k_pool, and v_pool must have the same dtype")
    if pool_head_dim != head_dim:
        raise ValueError("q and KV pools must have the same head_dim")
    if num_q_heads == 0 or num_kv_heads == 0 or num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if block_tables.shape[0] != num_seqs or context_lens.numel() != num_seqs:
        raise ValueError("q, block_tables, and context_lens must have matching sequence counts")
    if num_blocks == 0 or page_size == 0 or block_tables.shape[1] == 0:
        raise ValueError("KV pools and block_tables must have non-empty page dimensions")
    output = torch.empty_like(q)
    block_d = triton.next_power_of_2(head_dim)
    _paged_attention_decode_kernel[(num_seqs, num_q_heads)](
        q,
        k_pool,
        v_pool,
        block_tables,
        context_lens,
        output,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_pool.stride(0),
        k_pool.stride(1),
        k_pool.stride(2),
        k_pool.stride(3),
        block_tables.stride(0),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        scale,
        num_q_heads,
        num_kv_heads,
        head_dim,
        block_tables.shape[1],
        PAGE_SIZE=page_size,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
    )
    return output


def paged_attention_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Drop-in kernel implementation with the reference function's signature."""
    return paged_attention_decode_triton(q, k_pool, v_pool, block_tables, context_lens, scale)

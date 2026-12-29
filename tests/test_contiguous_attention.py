"""Correctness checks for contiguous GQA decode attention."""

import inspect

import pytest
import torch
import torch.nn.functional as F

from engine.attention import contiguous_attention_decode_reference
from engine.kernels.contiguous_attention import (
    contiguous_attention_decode,
    contiguous_attention_decode_triton,
)
from engine.kernels.paged_attention import paged_attention_decode_triton


def _make_case(context_lens, *, num_q_heads=4, num_kv_heads=2, head_dim=32, device="cpu"):
    torch.manual_seed(31)
    max_context = max(context_lens)
    q = torch.randn(len(context_lens), num_q_heads, head_dim, device=device, dtype=torch.float32)
    k_cache = torch.randn(
        len(context_lens), num_kv_heads, max_context, head_dim, device=device, dtype=torch.float32
    )
    v_cache = torch.randn_like(k_cache)
    lens = torch.tensor(context_lens, device=device, dtype=torch.int32)
    return q, k_cache, v_cache, lens


@pytest.mark.parametrize("context_lens", [(1,), (1, 15, 16, 17, 63, 64, 65, 257)])
def test_contiguous_attention_reference_matches_sdpa(context_lens):
    q, k_cache, v_cache, lens = _make_case(context_lens)
    output = contiguous_attention_decode_reference(
        q, k_cache, v_cache, lens, scale=q.shape[-1] ** -0.5
    )
    expected = torch.empty_like(output)
    n_rep = q.shape[1] // k_cache.shape[1]
    for seq_idx, context_len in enumerate(context_lens):
        keys = k_cache[seq_idx : seq_idx + 1, :, :context_len].repeat_interleave(n_rep, dim=1)
        values = v_cache[seq_idx : seq_idx + 1, :, :context_len].repeat_interleave(n_rep, dim=1)
        query = q[seq_idx : seq_idx + 1, :, None, :]
        expected[seq_idx] = F.scaled_dot_product_attention(
            query, keys, values, is_causal=False, scale=q.shape[-1] ** -0.5
        )[0, :, 0]
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton contiguous attention requires CUDA")
@pytest.mark.parametrize("context_lens", [(1,), (1, 15, 16, 17, 63, 64, 65, 257)])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("block_n", [16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_contiguous_attention_matches_reference(context_lens, head_dim, block_n, dtype):
    q, k_cache, v_cache, lens = _make_case(
        context_lens,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=head_dim,
        device="cuda",
    )
    q, k_cache, v_cache = (tensor.to(dtype) for tensor in (q, k_cache, v_cache))
    expected = contiguous_attention_decode_reference(
        q, k_cache, v_cache, lens, scale=head_dim ** -0.5
    )
    actual = contiguous_attention_decode_triton(
        q, k_cache, v_cache, lens, scale=head_dim ** -0.5, block_n=block_n
    )
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    else:
        torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)


def test_contiguous_reference_and_kernel_have_same_entry_signature():
    assert tuple(inspect.signature(contiguous_attention_decode_reference).parameters) == tuple(
        inspect.signature(contiguous_attention_decode).parameters
    )


def test_contiguous_kernel_rejects_non_power_of_two_tile_before_cuda_dispatch():
    q, k_cache, v_cache, lens = _make_case((1,))
    with pytest.raises(ValueError, match="positive power of two"):
        contiguous_attention_decode_triton(q, k_cache, v_cache, lens, 1.0, block_n=24)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton attention comparison requires CUDA")
def test_contiguous_and_paged_kernels_match_for_same_kv():
    context_lens = (1, 17, 64)
    page_size = 16
    batch, num_q_heads, num_kv_heads, head_dim = 3, 16, 8, 64
    q, k_cache, v_cache, lens = _make_case(
        context_lens,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        device="cuda",
    )

    blocks_per_seq = [(length + page_size - 1) // page_size for length in context_lens]
    max_blocks = max(blocks_per_seq)
    num_blocks = sum(blocks_per_seq) + 2
    k_pool = torch.zeros(num_blocks, page_size, num_kv_heads, head_dim, device="cuda")
    v_pool = torch.zeros_like(k_pool)
    block_tables = torch.zeros(batch, max_blocks, dtype=torch.int32, device="cuda")
    permutation = torch.randperm(num_blocks, device="cuda")
    page_idx = 0
    for seq_idx, (context_len, seq_blocks) in enumerate(zip(context_lens, blocks_per_seq)):
        for logical_page in range(seq_blocks):
            physical_page = permutation[page_idx]
            block_tables[seq_idx, logical_page] = physical_page
            start = logical_page * page_size
            end = min(start + page_size, context_len)
            k_pool[physical_page, : end - start] = k_cache[seq_idx, :, start:end].permute(1, 0, 2)
            v_pool[physical_page, : end - start] = v_cache[seq_idx, :, start:end].permute(1, 0, 2)
            page_idx += 1

    contiguous = contiguous_attention_decode_triton(
        q, k_cache, v_cache, lens, scale=head_dim ** -0.5
    )
    paged = paged_attention_decode_triton(
        q, k_pool, v_pool, block_tables, lens, scale=head_dim ** -0.5
    )
    torch.testing.assert_close(contiguous, paged, atol=1e-5, rtol=1e-4)

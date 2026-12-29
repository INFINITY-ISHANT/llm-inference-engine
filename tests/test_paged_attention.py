"""Correctness checks for the PyTorch and Triton paged attention paths."""

import math
import inspect

import pytest
import torch
import torch.nn.functional as F

from engine.attention import paged_attention_decode, paged_attention_decode_reference, paged_attention_reference
from engine.kernels.paged_attention import paged_attention_decode as paged_attention_decode_kernel
from engine.kernels.paged_attention import paged_attention_decode_triton


def _make_case(context_lens, *, page_size=16, num_q_heads=4, num_kv_heads=2, head_dim=32, device="cpu"):
    torch.manual_seed(17)
    blocks_per_seq = [math.ceil(length / page_size) for length in context_lens]
    max_blocks = max(blocks_per_seq)
    num_blocks = sum(blocks_per_seq) + 3
    k_pool = torch.randn(num_blocks, page_size, num_kv_heads, head_dim, device=device, dtype=torch.float32)
    v_pool = torch.randn(num_blocks, page_size, num_kv_heads, head_dim, device=device, dtype=torch.float32)
    permutation = torch.randperm(num_blocks, device=device)
    block_tables = torch.zeros(len(context_lens), max_blocks, device=device, dtype=torch.int32)
    physical_page = 0
    for seq_idx, seq_blocks in enumerate(blocks_per_seq):
        for logical_page in range(seq_blocks):
            block_tables[seq_idx, logical_page] = permutation[physical_page]
            physical_page += 1
    lens = torch.tensor(context_lens, device=device, dtype=torch.int32)
    q = torch.randn(len(context_lens), num_q_heads, head_dim, device=device, dtype=torch.float32)
    return q, k_pool, v_pool, block_tables, lens


@pytest.mark.parametrize("context_lens", [(1,), (1, 15, 16, 17, 32, 33)])
def test_paged_attention_reference_shapes_and_ragged_pages(context_lens):
    q, k_pool, v_pool, block_tables, lens = _make_case(context_lens)
    output = paged_attention_decode_reference(
        q, k_pool, v_pool, block_tables, lens, scale=q.shape[-1] ** -0.5
    )
    assert output.shape == q.shape
    assert torch.isfinite(output).all()

    expected = torch.empty_like(output)
    for seq_idx, context_len in enumerate(context_lens):
        positions = torch.arange(context_len)
        physical_pages = block_tables[seq_idx, positions // 16].long()
        page_offsets = positions % 16
        keys = k_pool[physical_pages, page_offsets].repeat_interleave(2, dim=1)
        values = v_pool[physical_pages, page_offsets].repeat_interleave(2, dim=1)
        keys = keys.permute(1, 0, 2).unsqueeze(0)
        values = values.permute(1, 0, 2).unsqueeze(0)
        query = q[seq_idx : seq_idx + 1, :, None, :]
        expected[seq_idx] = F.scaled_dot_product_attention(
            query, keys, values, is_causal=False, scale=q.shape[-1] ** -0.5
        )[0, :, 0]
    torch.testing.assert_close(output, expected, atol=1e-5, rtol=1e-4)


def test_paged_attention_multi_token_reference_uses_offset_causal_mask():
    context_lens = (17, 32)
    q_decode, k_pool, v_pool, block_tables, lens = _make_case(context_lens)
    q_len = 3
    q_block = torch.randn(2, q_len, q_decode.shape[1], q_decode.shape[2])
    output = paged_attention_reference(
        q_block, k_pool, v_pool, block_tables, lens, scale=q_decode.shape[-1] ** -0.5
    )

    for seq_idx, context_len in enumerate(context_lens):
        past_len = context_len - q_len
        positions = torch.arange(context_len)
        physical_pages = block_tables[seq_idx, positions // 16].long()
        page_offsets = positions % 16
        keys = k_pool[physical_pages, page_offsets].repeat_interleave(2, dim=1)
        values = v_pool[physical_pages, page_offsets].repeat_interleave(2, dim=1)
        keys = keys.permute(1, 0, 2).unsqueeze(0)
        values = values.permute(1, 0, 2).unsqueeze(0)
        query = q_block[seq_idx : seq_idx + 1].transpose(1, 2)
        query_positions = past_len + torch.arange(q_len)
        causal_mask = positions[None, :] <= query_positions[:, None]
        expected = F.scaled_dot_product_attention(
            query,
            keys,
            values,
            attn_mask=causal_mask,
            is_causal=False,
            scale=q_decode.shape[-1] ** -0.5,
        )[0].transpose(0, 1)
        torch.testing.assert_close(output[seq_idx], expected, atol=1e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton paged attention requires CUDA")
@pytest.mark.parametrize("context_lens", [(1,), (1, 15, 16, 17, 63, 64, 65, 257)])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("block_n", [16, 32, 64])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_triton_paged_attention_matches_reference_across_dtypes_and_tiles(
    context_lens, head_dim, block_n, dtype
):
    q, k_pool, v_pool, block_tables, lens = _make_case(
        context_lens,
        num_q_heads=16,
        num_kv_heads=8,
        head_dim=head_dim,
        device="cuda",
    )
    q, k_pool, v_pool = (tensor.to(dtype) for tensor in (q, k_pool, v_pool))
    expected = paged_attention_decode_reference(
        q, k_pool, v_pool, block_tables, lens, scale=head_dim ** -0.5
    )
    actual = paged_attention_decode_triton(
        q, k_pool, v_pool, block_tables, lens, scale=head_dim ** -0.5, block_n=block_n
    )
    if dtype == torch.float32:
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
    else:
        torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)


def test_reference_and_kernel_drop_in_entry_points_match():
    assert tuple(inspect.signature(paged_attention_decode).parameters) == tuple(
        inspect.signature(paged_attention_decode_kernel).parameters
    )


def test_paged_kernel_rejects_non_power_of_two_tile_before_cuda_dispatch():
    q, k_pool, v_pool, block_tables, lens = _make_case((1,))
    with pytest.raises(ValueError, match="positive power of two"):
        paged_attention_decode_triton(q, k_pool, v_pool, block_tables, lens, 1.0, block_n=24)

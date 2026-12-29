"""Correctness tests for the PyTorch paged-attention reference."""

import math

import pytest
import torch
import torch.nn.functional as F

from engine.attention_reference import paged_attention_decode_reference, paged_attention_reference


def _make_paged_kv(context_lens, *, page_size=4, num_kv_heads=2, head_dim=8):
    blocks_per_seq = [math.ceil(length / page_size) for length in context_lens]
    num_blocks = sum(blocks_per_seq) + 2
    k_pool = torch.randn(num_blocks, page_size, num_kv_heads, head_dim)
    v_pool = torch.randn_like(k_pool)
    block_tables = torch.zeros(len(context_lens), max(blocks_per_seq), dtype=torch.int32)
    permutation = torch.randperm(num_blocks)
    block_idx = 0
    for seq_idx, count in enumerate(blocks_per_seq):
        for logical_page in range(count):
            block_tables[seq_idx, logical_page] = permutation[block_idx]
            block_idx += 1
    return k_pool, v_pool, block_tables, torch.tensor(context_lens, dtype=torch.int32)


def test_paged_reference_decode_handles_mixed_ragged_contexts_and_shuffled_pages():
    torch.manual_seed(9)
    context_lens = (1, 5, 9)
    q = torch.randn(3, 4, 8)
    k_pool, v_pool, block_tables, lengths = _make_paged_kv(context_lens)
    output = paged_attention_decode_reference(q, k_pool, v_pool, block_tables, lengths, 8**-0.5)

    expected = []
    for seq_idx, length in enumerate(context_lens):
        positions = torch.arange(length)
        pages = block_tables[seq_idx, positions // 4].long()
        offsets = positions % 4
        keys = k_pool[pages, offsets].repeat_interleave(2, dim=1).permute(1, 0, 2)
        values = v_pool[pages, offsets].repeat_interleave(2, dim=1).permute(1, 0, 2)
        scores = torch.einsum("hd,hkd->hk", q[seq_idx], keys) * (8**-0.5)
        expected.append(torch.einsum("hk,hkd->hd", scores.softmax(-1), values))
    torch.testing.assert_close(output, torch.stack(expected), atol=1e-6, rtol=1e-5)


def test_paged_reference_multi_token_query_uses_offset_causal_mask():
    torch.manual_seed(11)
    context_lens = (5, 9)
    q_len = 3
    q = torch.randn(2, q_len, 4, 8)
    k_pool, v_pool, block_tables, lengths = _make_paged_kv(context_lens)
    output = paged_attention_reference(q, k_pool, v_pool, block_tables, lengths, 8**-0.5)

    for seq_idx, context_len in enumerate(context_lens):
        past_len = context_len - q_len
        positions = torch.arange(context_len)
        pages = block_tables[seq_idx, positions // 4].long()
        offsets = positions % 4
        keys = k_pool[pages, offsets].repeat_interleave(2, dim=1).permute(1, 0, 2)[None]
        values = v_pool[pages, offsets].repeat_interleave(2, dim=1).permute(1, 0, 2)[None]
        query = q[seq_idx : seq_idx + 1].transpose(1, 2)
        query_positions = past_len + torch.arange(q_len)
        mask = positions[None, :] <= query_positions[:, None]
        expected = F.scaled_dot_product_attention(
            query, keys, values, attn_mask=mask, is_causal=False, scale=8**-0.5
        )[0].transpose(0, 1)
        torch.testing.assert_close(output[seq_idx], expected, atol=1e-6, rtol=1e-5)


def test_paged_reference_rejects_query_block_longer_than_context():
    q = torch.randn(1, 2, 4, 8)
    k_pool, v_pool, block_tables, lengths = _make_paged_kv((1,))
    with pytest.raises(ValueError, match="include every token"):
        paged_attention_reference(q, k_pool, v_pool, block_tables, lengths, 8**-0.5)

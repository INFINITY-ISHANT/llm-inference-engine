"""Portable PyTorch fallback for the paged decode attention interface."""

import math

import torch


def paged_attention_decode_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Reference GQA attention for one query token per sequence."""
    if q.ndim != 3 or k_pool.ndim != 4 or v_pool.shape != k_pool.shape:
        raise ValueError("expected q rank 3 and matching rank-4 K/V pools")
    num_seqs, num_q_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, pool_head_dim = k_pool.shape
    if pool_head_dim != head_dim or num_q_heads % num_kv_heads:
        raise ValueError("query/KV head dimensions are incompatible")
    if block_tables.shape[0] != num_seqs or context_lens.numel() != num_seqs:
        raise ValueError("q, block_tables, and context_lens must have matching sequence counts")
    if page_size <= 0 or num_blocks <= 0:
        raise ValueError("K/V pools must contain at least one page")

    n_rep = num_q_heads // num_kv_heads
    output = []
    for seq_idx in range(num_seqs):
        context_len = int(context_lens[seq_idx].item())
        if context_len < 1 or math.ceil(context_len / page_size) > block_tables.shape[1]:
            raise ValueError(f"invalid context length {context_len} for sequence {seq_idx}")
        positions = torch.arange(context_len, device=q.device)
        pages = block_tables[seq_idx, positions // page_size].long()
        offsets = positions % page_size
        if torch.any((pages < 0) | (pages >= num_blocks)):
            raise ValueError(f"sequence {seq_idx} contains an invalid physical block id")
        keys = k_pool[pages, offsets].repeat_interleave(n_rep, dim=1).permute(1, 0, 2).float()
        values = v_pool[pages, offsets].repeat_interleave(n_rep, dim=1).permute(1, 0, 2).float()
        scores = torch.einsum("hd,hkd->hk", q[seq_idx].float(), keys) * scale
        probabilities = torch.softmax(scores, dim=-1)
        output.append(torch.einsum("hk,hkd->hd", probabilities, values).to(q.dtype))
    return torch.stack(output)


def paged_attention_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Reference paged attention for decode or offset-causal query blocks.

    For rank-4 ``q`` the layout is ``(num_seqs, q_len, num_q_heads, head_dim)``.
    ``context_lens`` includes the complete query block after its K/V entries
    have been written. Query ``i`` can attend through ``context_len - q_len + i``.
    """
    if q.ndim == 3:
        return paged_attention_decode_reference(q, k_pool, v_pool, block_tables, context_lens, scale)
    if q.ndim != 4:
        raise ValueError(f"q must have rank 3 or 4, got {q.ndim}")
    num_seqs, q_len, num_q_heads, head_dim = q.shape
    if q_len <= 0:
        raise ValueError("q_len must be positive")
    if context_lens.ndim != 1 or context_lens.numel() != num_seqs:
        raise ValueError("q and context_lens must have matching sequence counts")
    if k_pool.ndim != 4 or k_pool.shape[2] == 0 or num_q_heads % k_pool.shape[2]:
        raise ValueError("query/KV head dimensions are incompatible")
    if k_pool.shape[3] != head_dim:
        raise ValueError("q and KV pools must have the same head_dim")

    outputs = []
    for seq_idx in range(num_seqs):
        context_len = int(context_lens[seq_idx].item())
        past_len = context_len - q_len
        if past_len < 0:
            raise ValueError("context_lens must include every token in the query block")
        seq_outputs = []
        for query_idx in range(q_len):
            visible_len = past_len + query_idx + 1
            one_query = paged_attention_decode_reference(
                q[seq_idx : seq_idx + 1, query_idx],
                k_pool,
                v_pool,
                block_tables[seq_idx : seq_idx + 1],
                torch.tensor([visible_len], dtype=context_lens.dtype, device=context_lens.device),
                scale,
            )
            seq_outputs.append(one_query[0])
        outputs.append(torch.stack(seq_outputs))
    return torch.stack(outputs)

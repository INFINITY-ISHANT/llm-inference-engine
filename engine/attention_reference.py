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

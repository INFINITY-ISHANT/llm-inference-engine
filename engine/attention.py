"""Pure-PyTorch references for paged grouped-query attention."""

import math

import torch


def contiguous_attention_decode_reference(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Pure-PyTorch GQA decode over contiguous per-sequence KV caches.

    Args:
        q: ``(num_seqs, num_q_heads, head_dim)``.
        k_cache: ``(num_seqs, num_kv_heads, max_context, head_dim)``.
        v_cache: Same layout as ``k_cache``.
        context_lens: ``(num_seqs,)`` lengths including the query token's K/V.
        scale: Attention scale, normally ``head_dim ** -0.5``.
    """
    if q.ndim != 3:
        raise ValueError(f"q must have rank 3, got shape {tuple(q.shape)}")
    if k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("k_cache and v_cache must have the same rank-4 shape")
    if context_lens.ndim != 1:
        raise ValueError("context_lens must have rank 1")

    num_seqs, num_q_heads, head_dim = q.shape
    cache_seqs, num_kv_heads, max_context, cache_head_dim = k_cache.shape
    if cache_seqs != num_seqs or context_lens.numel() != num_seqs:
        raise ValueError("q, KV caches, and context_lens must have matching sequence counts")
    if cache_head_dim != head_dim:
        raise ValueError("q and KV caches must have the same head_dim")
    if num_kv_heads == 0 or num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")

    n_rep = num_q_heads // num_kv_heads
    outputs = []
    for seq_idx in range(num_seqs):
        context_len = int(context_lens[seq_idx].item())
        if context_len < 1 or context_len > max_context:
            raise ValueError(
                f"sequence {seq_idx} context length {context_len} is outside [1, {max_context}]"
            )
        keys = k_cache[seq_idx, :, :context_len].repeat_interleave(n_rep, dim=0).float()
        values = v_cache[seq_idx, :, :context_len].repeat_interleave(n_rep, dim=0).float()
        scores = torch.einsum("hd,hkd->hk", q[seq_idx].float(), keys) * scale
        probabilities = torch.softmax(scores, dim=-1)
        outputs.append(torch.einsum("hk,hkd->hd", probabilities, values).to(q.dtype))
    return torch.stack(outputs, dim=0)


def paged_attention_decode_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Attend over paged KV for one query token per sequence.

    Args:
        q: ``(num_seqs, num_q_heads, head_dim)``.
        k_pool: ``(num_blocks, page_size, num_kv_heads, head_dim)``.
        v_pool: Same layout as ``k_pool``.
        block_tables: ``(num_seqs, max_blocks_per_seq)`` logical-to-physical pages.
        context_lens: Number of cached tokens, including the just-written query token.
        scale: Attention scale, normally ``head_dim ** -0.5``.

    Returns:
        Attention output with shape and dtype matching ``q``.

    This deliberately favors clarity over speed. It gathers just the valid
    prefix for each sequence and expands KV heads for the reference calculation.
    The Triton implementation groups query heads and never creates these copies.
    """
    if q.ndim != 3:
        raise ValueError(f"q must have rank 3, got shape {tuple(q.shape)}")
    if k_pool.ndim != 4 or v_pool.shape != k_pool.shape:
        raise ValueError("k_pool and v_pool must have the same rank-4 shape")
    if block_tables.ndim != 2 or context_lens.ndim != 1:
        raise ValueError("block_tables must be rank 2 and context_lens rank 1")

    num_seqs, num_q_heads, head_dim = q.shape
    num_blocks, page_size, num_kv_heads, pool_head_dim = k_pool.shape
    if pool_head_dim != head_dim:
        raise ValueError(f"q head_dim {head_dim} does not match pool head_dim {pool_head_dim}")
    if block_tables.shape[0] != num_seqs or context_lens.numel() != num_seqs:
        raise ValueError("q, block_tables, and context_lens must have matching sequence counts")
    if num_kv_heads == 0 or num_q_heads % num_kv_heads:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
    if block_tables.shape[1] == 0:
        raise ValueError("block_tables must contain at least one page column")
    if num_blocks == 0 or page_size == 0:
        raise ValueError("KV pools must contain at least one block and one token per block")

    n_rep = num_q_heads // num_kv_heads
    outputs = []
    for seq_idx in range(num_seqs):
        context_len = int(context_lens[seq_idx].item())
        if context_len < 1:
            raise ValueError("decode context lengths must be at least one")
        num_pages = math.ceil(context_len / page_size)
        if num_pages > block_tables.shape[1]:
            raise ValueError(
                f"sequence {seq_idx} needs {num_pages} pages, but block_tables has "
                f"{block_tables.shape[1]} columns"
            )

        token_positions = torch.arange(context_len, device=q.device)
        logical_pages = token_positions // page_size
        page_offsets = token_positions % page_size
        physical_pages = block_tables[seq_idx, logical_pages].long()
        if torch.any((physical_pages < 0) | (physical_pages >= num_blocks)):
            raise ValueError(f"sequence {seq_idx} has an out-of-range physical page")

        # (context, kv_heads, D) -> (q_heads, context, D)
        keys = k_pool[physical_pages, page_offsets].repeat_interleave(n_rep, dim=1)
        values = v_pool[physical_pages, page_offsets].repeat_interleave(n_rep, dim=1)
        keys = keys.permute(1, 0, 2).float()
        values = values.permute(1, 0, 2).float()

        scores = torch.einsum("hd,hkd->hk", q[seq_idx].float(), keys) * scale
        probabilities = torch.softmax(scores, dim=-1)
        outputs.append(torch.einsum("hk,hkd->hd", probabilities, values).to(q.dtype))

    return torch.stack(outputs, dim=0)


def paged_attention_decode(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Default paged decode entry point, backed by the PyTorch reference."""
    return paged_attention_decode_reference(q, k_pool, v_pool, block_tables, context_lens, scale)


def paged_attention_reference(
    q: torch.Tensor,
    k_pool: torch.Tensor,
    v_pool: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Paged attention reference for decode or a causal multi-token query block.

    For rank-4 ``q`` the shape is ``(num_seqs, q_len, num_q_heads, head_dim)``.
    ``context_lens`` is the total cache length after all query-block K/V have
    been written. Query position ``i`` may attend through key
    ``context_len - q_len + i``.
    """
    if q.ndim == 3:
        return paged_attention_decode_reference(
            q, k_pool, v_pool, block_tables, context_lens, scale
        )
    if q.ndim != 4:
        raise ValueError(f"q must have rank 3 or 4, got shape {tuple(q.shape)}")

    num_seqs, q_len, num_q_heads, head_dim = q.shape
    if q_len < 1:
        raise ValueError("q_len must be at least one")
    if context_lens.numel() != num_seqs:
        raise ValueError("q and context_lens must have matching sequence counts")
    if k_pool.shape[2] == 0 or num_q_heads % k_pool.shape[2]:
        raise ValueError("num_q_heads must be divisible by num_kv_heads")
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
        outputs.append(torch.stack(seq_outputs, dim=0))

    result = torch.stack(outputs, dim=0)
    if result.shape != (num_seqs, q_len, num_q_heads, head_dim):
        raise RuntimeError("internal paged attention output shape mismatch")
    return result

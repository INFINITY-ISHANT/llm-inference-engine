"""Fixed-size paged KV block allocation for request sequences."""

import math
from typing import Hashable, Iterable

import torch


class BlockManager:
    """Allocate and release fixed-size KV pages for active sequences.

    Physical block zero is an ordinary block. Unused entries in returned block
    tables are zero-filled and are valid only when masked by context length.
    """

    def __init__(self, num_blocks: int, page_size: int = 16, device: torch.device | str = "cpu") -> None:
        if num_blocks < 0:
            raise ValueError("num_blocks must be non-negative")
        if page_size <= 0:
            raise ValueError("page_size must be positive")
        self.num_blocks = num_blocks
        self.page_size = page_size
        self.device = torch.device(device)
        self._free_blocks = list(range(num_blocks))
        self._seq_blocks: dict[Hashable, list[int]] = {}
        self._seq_lens: dict[Hashable, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)

    def can_allocate(self, num_tokens: int) -> bool:
        """Return whether a fresh sequence can reserve ``num_tokens`` slots."""
        if num_tokens < 0:
            return False
        blocks_needed = math.ceil(num_tokens / self.page_size)
        return blocks_needed <= self.num_free_blocks

    def allocate(self, seq_id: Hashable, num_tokens: int) -> None:
        """Reserve enough pages for a new sequence and set its current length."""
        if seq_id in self._seq_blocks:
            raise ValueError(f"sequence {seq_id!r} is already allocated")
        if num_tokens < 0:
            raise ValueError("num_tokens must be non-negative")
        blocks_needed = math.ceil(num_tokens / self.page_size)
        if blocks_needed > self.num_free_blocks:
            raise MemoryError(
                f"need {blocks_needed} KV blocks for {num_tokens} tokens, "
                f"but only {self.num_free_blocks} are free"
            )
        blocks = [self._free_blocks.pop() for _ in range(blocks_needed)]
        self._seq_blocks[seq_id] = blocks
        self._seq_lens[seq_id] = num_tokens

    def append_slot(self, seq_id: Hashable) -> int:
        """Reserve and return the flat slot id for the next sequence token."""
        self._require_sequence(seq_id)
        seq_len = self._seq_lens[seq_id]
        block_idx, offset = divmod(seq_len, self.page_size)
        blocks = self._seq_blocks[seq_id]
        if offset == 0:
            if not self._free_blocks:
                raise MemoryError("no free KV blocks remain for the next token")
            blocks.append(self._free_blocks.pop())
        physical_block = blocks[block_idx]
        self._seq_lens[seq_id] = seq_len + 1
        return physical_block * self.page_size + offset

    def can_append_slot(self, seq_id: Hashable) -> bool:
        """Return whether the next token slot can be reserved without blocking."""
        self._require_sequence(seq_id)
        return self._seq_lens[seq_id] % self.page_size != 0 or bool(self._free_blocks)

    def free(self, seq_id: Hashable) -> None:
        """Release every page owned by a sequence and remove its metadata."""
        self._require_sequence(seq_id)
        self._free_blocks.extend(self._seq_blocks.pop(seq_id))
        del self._seq_lens[seq_id]

    def rollback(self, seq_id: Hashable, num_tokens: int) -> None:
        """Discard the final ``num_tokens`` logical tokens and release empty pages."""
        self._require_sequence(seq_id)
        current_len = self._seq_lens[seq_id]
        if num_tokens < 0 or num_tokens > current_len:
            raise ValueError(
                f"cannot roll back {num_tokens} tokens from sequence length {current_len}"
            )
        new_len = current_len - num_tokens
        blocks_to_keep = math.ceil(new_len / self.page_size)
        blocks = self._seq_blocks[seq_id]
        self._free_blocks.extend(blocks[blocks_to_keep:])
        del blocks[blocks_to_keep:]
        self._seq_lens[seq_id] = new_len

    def seq_len(self, seq_id: Hashable) -> int:
        """Return the number of tokens currently reserved for a sequence."""
        self._require_sequence(seq_id)
        return self._seq_lens[seq_id]

    def block_table(self, seq_id: Hashable, max_blocks: int | None = None) -> torch.Tensor:
        """Return one int32 padded block table for ``seq_id``."""
        self._require_sequence(seq_id)
        blocks = self._seq_blocks[seq_id]
        width = len(blocks) if max_blocks is None else max_blocks
        if width < len(blocks):
            raise ValueError(f"max_blocks={width} is smaller than the sequence's {len(blocks)} blocks")
        table = torch.zeros(width, dtype=torch.int32, device=self.device)
        if blocks:
            table[: len(blocks)] = torch.tensor(blocks, dtype=torch.int32, device=self.device)
        return table

    def block_tables(
        self, seq_ids: Iterable[Hashable], max_blocks_per_seq: int | None = None
    ) -> torch.Tensor:
        """Return padded int32 block tables for a batch of allocated sequences."""
        seq_ids = list(seq_ids)
        for seq_id in seq_ids:
            self._require_sequence(seq_id)
        needed = max((len(self._seq_blocks[seq_id]) for seq_id in seq_ids), default=0)
        width = needed if max_blocks_per_seq is None else max_blocks_per_seq
        if width < needed:
            raise ValueError(f"max_blocks_per_seq={width} is smaller than the batch requirement {needed}")
        result = torch.zeros((len(seq_ids), width), dtype=torch.int32, device=self.device)
        for row, seq_id in enumerate(seq_ids):
            blocks = self._seq_blocks[seq_id]
            if blocks:
                result[row, : len(blocks)] = torch.tensor(blocks, dtype=torch.int32, device=self.device)
        return result

    def context_lens(self, seq_ids: Iterable[Hashable]) -> torch.Tensor:
        """Return int32 token lengths for a batch, in the requested sequence order."""
        seq_ids = list(seq_ids)
        for seq_id in seq_ids:
            self._require_sequence(seq_id)
        return torch.tensor(
            [self._seq_lens[seq_id] for seq_id in seq_ids], dtype=torch.int32, device=self.device
        )

    def slots(self, seq_id: Hashable, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Return flat int64 pool slots for logical token positions ``[start, end)``."""
        self._require_sequence(seq_id)
        seq_len = self._seq_lens[seq_id]
        end = seq_len if end is None else end
        if start < 0 or end < start or end > seq_len:
            raise ValueError(f"slot range [{start}, {end}) is outside sequence length {seq_len}")
        if start == end:
            return torch.empty(0, dtype=torch.int64, device=self.device)
        positions = torch.arange(start, end, dtype=torch.int64, device=self.device)
        table = torch.tensor(self._seq_blocks[seq_id], dtype=torch.int64, device=self.device)
        return table[positions // self.page_size] * self.page_size + positions % self.page_size

    def _require_sequence(self, seq_id: Hashable) -> None:
        if seq_id not in self._seq_blocks:
            raise KeyError(f"sequence {seq_id!r} has no allocated KV blocks")

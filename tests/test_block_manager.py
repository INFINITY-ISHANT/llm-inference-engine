"""Unit tests for paged KV block allocation."""

import pytest
import torch

from engine.block_manager import BlockManager


def test_allocate_returns_slots_and_padded_block_table():
    manager = BlockManager(num_blocks=8, page_size=4)
    manager.allocate("a", 5)

    table = manager.block_table("a", max_blocks=4)
    slots = manager.slots("a")
    assert table.dtype == torch.int32
    assert table.shape == (4,)
    assert torch.equal(table[2:], torch.zeros(2, dtype=torch.int32))
    assert slots.tolist() == [int(table[0]) * 4, int(table[0]) * 4 + 1, int(table[0]) * 4 + 2, int(table[0]) * 4 + 3, int(table[1]) * 4]
    assert manager.seq_len("a") == 5


def test_append_allocates_a_page_only_at_page_boundary():
    manager = BlockManager(num_blocks=3, page_size=4)
    manager.allocate(1, 3)
    first_table = manager.block_table(1)
    next_slot = manager.append_slot(1)
    assert next_slot == int(first_table[0]) * 4 + 3
    assert manager.num_free_blocks == 2

    new_page_slot = manager.append_slot(1)
    assert new_page_slot % 4 == 0
    assert new_page_slot // 4 != int(first_table[0])
    assert manager.num_free_blocks == 1
    assert manager.seq_len(1) == 5


def test_capacity_failure_does_not_partially_allocate():
    manager = BlockManager(num_blocks=2, page_size=4)
    assert manager.can_allocate(8)
    manager.allocate("a", 5)
    free_before = manager.num_free_blocks

    assert not manager.can_allocate(5)
    with pytest.raises(MemoryError):
        manager.allocate("b", 5)
    assert manager.num_free_blocks == free_before
    assert manager.seq_len("a") == 5


def test_free_releases_blocks_for_reuse():
    manager = BlockManager(num_blocks=2, page_size=4)
    manager.allocate("a", 8)
    assert manager.num_free_blocks == 0
    manager.free("a")
    assert manager.num_free_blocks == 2
    with pytest.raises(KeyError):
        manager.seq_len("a")
    manager.allocate("b", 8)
    assert manager.seq_len("b") == 8


def test_rollback_releases_whole_trailing_pages_and_keeps_valid_slots():
    manager = BlockManager(num_blocks=4, page_size=4)
    manager.allocate("a", 9)
    original_blocks = manager.block_table("a").tolist()
    manager.rollback("a", 1)
    assert manager.seq_len("a") == 8
    assert manager.block_table("a").tolist() == original_blocks[:2]
    assert manager.num_free_blocks == 2

    manager.rollback("a", 5)
    assert manager.seq_len("a") == 3
    assert manager.slots("a").tolist() == [original_blocks[0] * 4 + i for i in range(3)]
    assert manager.num_free_blocks == 3


def test_batch_tables_and_lengths_preserve_requested_order():
    manager = BlockManager(num_blocks=8, page_size=4)
    manager.allocate("short", 2)
    manager.allocate("long", 6)
    tables = manager.block_tables(["long", "short"], max_blocks_per_seq=4)
    lens = manager.context_lens(["long", "short"])
    assert tables.shape == (2, 4)
    assert lens.tolist() == [6, 2]
    assert torch.equal(tables[0, :2], manager.block_table("long"))
    assert torch.equal(tables[1, 1:], torch.zeros(3, dtype=torch.int32))


def test_invalid_operations_are_rejected():
    manager = BlockManager(num_blocks=2, page_size=4)
    with pytest.raises(ValueError):
        manager.allocate("negative", -1)
    manager.allocate("a", 0)
    with pytest.raises(ValueError):
        manager.allocate("a", 1)
    with pytest.raises(ValueError):
        manager.rollback("a", 1)
    with pytest.raises(KeyError):
        manager.free("missing")

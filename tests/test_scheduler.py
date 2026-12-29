"""Unit tests for the MVP scheduler and generation loop."""

import pytest
import torch

from engine.block_manager import BlockManager
from engine.engine import Engine
from engine.scheduler import Scheduler


def test_scheduler_batches_prefill_then_schedules_decode_slots():
    manager = BlockManager(num_blocks=8, page_size=4)
    scheduler = Scheduler(manager, max_num_seqs=2)
    a = scheduler.add_request([10, 11, 12], max_new_tokens=3)
    b = scheduler.add_request([20, 21], max_new_tokens=3)

    phase, batch = scheduler.schedule()
    assert phase == "prefill"
    assert [seq.seq_id for seq in batch] == [a, b]
    scheduler.postprocess(batch, [30, 31])

    phase, batch = scheduler.schedule()
    assert phase == "decode"
    assert [seq.last_token for seq in batch] == [30, 31]
    assert all(seq.pending_slot is not None for seq in batch)
    assert manager.context_lens([a, b]).tolist() == [4, 3]
    scheduler.postprocess(batch, [40, 41])
    assert scheduler.num_running == 2


def test_scheduler_admits_waiting_request_after_finished_sequence_frees_blocks():
    manager = BlockManager(num_blocks=1, page_size=4)
    scheduler = Scheduler(manager, max_num_seqs=2)
    first = scheduler.add_request([1, 2], max_new_tokens=1, eos_token_id=99)
    second = scheduler.add_request([3, 4, 5, 6], max_new_tokens=1)

    phase, batch = scheduler.schedule()
    assert phase == "prefill"
    assert [seq.seq_id for seq in batch] == [first]
    assert scheduler.num_waiting == 1
    scheduler.postprocess(batch, [99])
    assert scheduler.result(first) == [99]
    assert manager.num_free_blocks == 1

    phase, batch = scheduler.schedule()
    assert phase == "prefill"
    assert [seq.seq_id for seq in batch] == [second]
    scheduler.postprocess(batch, [7])
    assert scheduler.result(second) == [7]


def test_waiting_request_joins_while_an_existing_request_is_running():
    manager = BlockManager(num_blocks=3, page_size=4)
    scheduler = Scheduler(manager, max_num_seqs=2)
    first = scheduler.add_request([1], max_new_tokens=3)
    phase, batch = scheduler.schedule()
    assert phase == "prefill"
    scheduler.postprocess(batch, [10])

    second = scheduler.add_request([2, 3, 4, 5, 6], max_new_tokens=3)
    phase, batch = scheduler.schedule()
    assert phase == "prefill"
    assert [seq.seq_id for seq in batch] == [second]
    assert scheduler.num_running == 2
    scheduler.postprocess(batch, [20])

    phase, batch = scheduler.schedule()
    assert phase == "decode"
    assert {seq.seq_id for seq in batch} == {first, second}


def test_scheduler_rejects_invalid_request_lifecycle_operations():
    manager = BlockManager(num_blocks=4, page_size=4)
    scheduler = Scheduler(manager)
    with pytest.raises(ValueError):
        scheduler.add_request([], max_new_tokens=2)
    with pytest.raises(ValueError):
        scheduler.add_request([1], max_new_tokens=0)
    seq_id = scheduler.add_request([1], max_new_tokens=1, seq_id=12)
    with pytest.raises(ValueError):
        scheduler.add_request([2], max_new_tokens=1, seq_id=seq_id)


class _FakeConfig:
    eos_token_id = 2


class _FakeRunner:
    device = torch.device("cpu")
    num_blocks = 8
    page_size = 4
    config = _FakeConfig()

    def prefill(self, input_ids, positions, cu_seqlens, slot_mapping):
        logits = torch.zeros(cu_seqlens.numel() - 1, 8)
        logits[:, 5] = 1
        return logits

    def decode(self, last_tokens, positions, block_tables, context_lens, slot_mapping):
        logits = torch.zeros(last_tokens.numel(), 8)
        logits[:, 2] = 1
        return logits


def test_engine_runs_prefill_and_decode_until_eos():
    manager = BlockManager(num_blocks=8, page_size=4)
    engine = Engine(_FakeRunner(), manager, max_num_seqs=2)
    assert engine.generate([[10, 11, 12], [20, 21]], max_new_tokens=4) == [[5, 2], [5, 2]]
    assert manager.num_free_blocks == manager.num_blocks

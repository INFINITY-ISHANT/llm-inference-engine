"""Small generation loop joining the runner, block manager, and scheduler."""

import torch

from engine.block_manager import BlockManager
from engine.model_runner import ModelRunner
from engine.scheduler import Scheduler, Sequence


class Engine:
    """Greedy generation over packed prefill and continuous decode batches."""

    def __init__(self, runner: ModelRunner, block_manager: BlockManager, max_num_seqs: int = 16) -> None:
        if block_manager.num_blocks != runner.num_blocks or block_manager.page_size != runner.page_size:
            raise ValueError("runner and block_manager must use the same KV pool size and page size")
        self.runner = runner
        self.block_manager = block_manager
        self.scheduler = Scheduler(block_manager, max_num_seqs=max_num_seqs)
        eos = runner.config.eos_token_id
        self.eos_token_id = eos

    def generate(
        self, prompts: list[list[int]], max_new_tokens: int, *, stop_on_eos: bool = True
    ) -> list[list[int]]:
        """Generate greedy tokens, stopping at EOS unless ``stop_on_eos`` is false."""
        if not prompts:
            return []
        eos_token_id = self.eos_token_id if stop_on_eos else None
        seq_ids = [
            self.scheduler.add_request(prompt, max_new_tokens, eos_token_id=eos_token_id)
            for prompt in prompts
        ]

        while self.scheduler.has_work:
            phase, seqs = self.scheduler.schedule()
            if phase is None:
                blocked = self.scheduler.num_waiting
                raise MemoryError(f"cannot schedule {blocked} waiting request(s) with the available KV blocks")
            if phase == "prefill":
                logits = self._prefill(seqs)
            elif phase == "decode":
                logits = self._decode(seqs)
            else:
                raise RuntimeError(f"unknown scheduler phase {phase!r}")
            self.scheduler.postprocess(seqs, torch.argmax(logits, dim=-1))

        failures = [(seq_id, self.scheduler.failure(seq_id)) for seq_id in seq_ids]
        failures = [(seq_id, error) for seq_id, error in failures if error is not None]
        if failures:
            raise MemoryError(f"one or more requests ran out of KV capacity: {failures}")
        return [self.scheduler.result(seq_id) for seq_id in seq_ids]

    def _prefill(self, seqs: list[Sequence]) -> torch.Tensor:
        device = self.runner.device
        token_parts = [torch.tensor(seq.prompt_token_ids, dtype=torch.int64, device=device) for seq in seqs]
        position_parts = [torch.arange(len(seq.prompt_token_ids), dtype=torch.int64, device=device) for seq in seqs]
        input_ids = torch.cat(token_parts)
        positions = torch.cat(position_parts)
        lengths = [len(seq.prompt_token_ids) for seq in seqs]
        cu_seqlens = torch.tensor(
            [0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device=device
        )
        slots = torch.cat([self.block_manager.slots(seq.seq_id) for seq in seqs])
        return self.runner.prefill(input_ids, positions, cu_seqlens, slots)

    def _decode(self, seqs: list[Sequence]) -> torch.Tensor:
        device = self.runner.device
        seq_ids = [seq.seq_id for seq in seqs]
        last_tokens = torch.tensor([seq.last_token for seq in seqs], dtype=torch.int64, device=device)
        slot_mapping = torch.tensor(
            [seq.pending_slot for seq in seqs], dtype=torch.int64, device=device
        )
        context_lens = self.block_manager.context_lens(seq_ids)
        positions = context_lens.to(torch.int64) - 1
        block_tables = self.block_manager.block_tables(seq_ids)
        return self.runner.decode(last_tokens, positions, block_tables, context_lens, slot_mapping)

"""MVP continuous-batching scheduler for prefill and decode steps."""

from collections import deque
from collections.abc import Iterable, Sequence as SequenceType
from dataclasses import dataclass, field

import torch

from engine.block_manager import BlockManager


@dataclass
class Sequence:
    """A user request and its generated-token state."""

    seq_id: int
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    eos_token_ids: frozenset[int] = frozenset()
    output_token_ids: list[int] = field(default_factory=list)
    status: str = "waiting"
    error: str | None = None
    pending_slot: int | None = None

    @property
    def last_token(self) -> int:
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]


class Scheduler:
    """Schedule all prefill work together and then continuous decode batches.

    A scheduler step contains one phase only. Waiting sequences that fit are
    admitted as a prefill batch; otherwise active sequences enter decode.
    """

    def __init__(self, block_manager: BlockManager, max_num_seqs: int = 16) -> None:
        if max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        self.block_manager = block_manager
        self.max_num_seqs = max_num_seqs
        self._waiting: deque[Sequence] = deque()
        self._running: dict[int, Sequence] = {}
        self._finished: dict[int, Sequence] = {}
        self._failed: dict[int, Sequence] = {}
        self._known_ids: set[int] = set()
        self._next_seq_id = 0

    @property
    def has_work(self) -> bool:
        return bool(self._waiting or self._running)

    @property
    def num_waiting(self) -> int:
        return len(self._waiting)

    @property
    def num_running(self) -> int:
        return len(self._running)

    def add_request(
        self,
        prompt_token_ids: SequenceType[int],
        max_new_tokens: int,
        *,
        seq_id: int | None = None,
        eos_token_id: int | Iterable[int] | None = None,
    ) -> int:
        """Queue one non-empty prompt and return its request id."""
        prompt = tuple(int(token) for token in prompt_token_ids)
        if not prompt:
            raise ValueError("prompt_token_ids must not be empty")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        if seq_id is None:
            while self._next_seq_id in self._known_ids:
                self._next_seq_id += 1
            seq_id = self._next_seq_id
            self._next_seq_id += 1
        if seq_id in self._known_ids:
            raise ValueError(f"sequence id {seq_id} has already been used")
        if eos_token_id is None:
            eos_ids = frozenset()
        elif isinstance(eos_token_id, int):
            eos_ids = frozenset((eos_token_id,))
        else:
            eos_ids = frozenset(int(token) for token in eos_token_id)
        seq = Sequence(seq_id, prompt, max_new_tokens, eos_ids)
        self._waiting.append(seq)
        self._known_ids.add(seq_id)
        return seq_id

    def schedule(self) -> tuple[str | None, list[Sequence]]:
        """Return the next phase and its sequences, or ``(None, [])`` if idle."""
        prefill_batch: list[Sequence] = []
        remaining: deque[Sequence] = deque()
        while self._waiting:
            seq = self._waiting.popleft()
            at_capacity = len(self._running) >= self.max_num_seqs
            if not at_capacity and self.block_manager.can_allocate(len(seq.prompt_token_ids)):
                self.block_manager.allocate(seq.seq_id, len(seq.prompt_token_ids))
                seq.status = "running"
                self._running[seq.seq_id] = seq
                prefill_batch.append(seq)
            else:
                remaining.append(seq)
        self._waiting = remaining
        if prefill_batch:
            return "prefill", prefill_batch

        decode_batch: list[Sequence] = []
        for seq in list(self._running.values()):
            if not self.block_manager.can_append_slot(seq.seq_id):
                seq.status = "failed"
                seq.error = "KV block pool is full before the next decode token"
                self.block_manager.free(seq.seq_id)
                del self._running[seq.seq_id]
                self._failed[seq.seq_id] = seq
                continue
            seq.pending_slot = self.block_manager.append_slot(seq.seq_id)
            decode_batch.append(seq)
        if decode_batch:
            return "decode", decode_batch
        return None, []

    def postprocess(self, seqs: SequenceType[Sequence], new_tokens: torch.Tensor | SequenceType[int]) -> None:
        """Record one newly sampled token per scheduled sequence."""
        if isinstance(new_tokens, torch.Tensor):
            tokens = new_tokens.detach().reshape(-1).cpu().tolist()
        else:
            tokens = [int(token) for token in new_tokens]
        if len(tokens) != len(seqs):
            raise ValueError("postprocess requires one new token per scheduled sequence")

        for seq, token in zip(seqs, tokens):
            if seq.seq_id not in self._running or seq.status != "running":
                raise ValueError(f"sequence {seq.seq_id} is not in the running batch")
            seq.output_token_ids.append(int(token))
            seq.pending_slot = None
            if len(seq.output_token_ids) >= seq.max_new_tokens or token in seq.eos_token_ids:
                seq.status = "finished"
                self.block_manager.free(seq.seq_id)
                del self._running[seq.seq_id]
                self._finished[seq.seq_id] = seq

    def result(self, seq_id: int) -> list[int]:
        """Return generated tokens for a finished request."""
        if seq_id in self._failed:
            raise RuntimeError(self._failed[seq_id].error)
        if seq_id not in self._finished:
            raise KeyError(f"sequence {seq_id} has not finished")
        return list(self._finished[seq_id].output_token_ids)

    def failure(self, seq_id: int) -> str | None:
        """Return a request failure message, if it failed from pool exhaustion."""
        seq = self._failed.get(seq_id)
        return None if seq is None else seq.error

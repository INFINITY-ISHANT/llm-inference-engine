"""CPU-safe tests for greedy speculative decoding."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from speculative_decoding import SpeculativeDecoder, accept_draft_tokens, verify_draft_tokens


class TransitionModel(nn.Module):
    """Tiny deterministic causal model whose next token depends on the current token."""

    def __init__(self, transitions: dict[int, int], eos_token_id: int = 15) -> None:
        super().__init__()
        self.transitions = transitions
        self.config = SimpleNamespace(eos_token_id=eos_token_id)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        assert use_cache is False
        assert attention_mask is not None
        assert attention_mask.shape == input_ids.shape
        assert torch.all(attention_mask == 1)
        logits = torch.full((*input_ids.shape, 16), -100.0, device=input_ids.device)
        for position, token in enumerate(input_ids[0].tolist()):
            predicted = self.transitions.get(token, token)
            logits[0, position, predicted] = 1.0
        return SimpleNamespace(logits=logits)


def make_decoder(
    draft: dict[int, int],
    target: dict[int, int],
    *,
    proposal_length: int = 3,
    eos_token_id: int | tuple[int, ...] | None = (),
) -> SpeculativeDecoder:
    return SpeculativeDecoder(
        TransitionModel(draft),
        TransitionModel(target),
        proposal_length=proposal_length,
        eos_token_id=eos_token_id,
        device="cpu",
    )


def test_every_proposal_is_accepted_and_generation_limit_prevents_bonus():
    decoder = make_decoder({1: 2, 2: 3, 3: 4}, {1: 2, 2: 3, 3: 4})
    assert decoder.generate(torch.tensor([1]), max_new_tokens=3).tolist() == [1, 2, 3, 4]


def test_first_proposal_rejection_emits_target_correction_once():
    decoder = make_decoder({1: 8}, {1: 2}, proposal_length=3)
    assert decoder.generate(torch.tensor([1]), max_new_tokens=1).tolist() == [1, 2]


def test_middle_proposal_rejection_discards_suffix_and_emits_correction():
    decoder = make_decoder({1: 2, 2: 3, 3: 8}, {1: 2, 2: 3, 3: 9})
    assert decoder.generate(torch.tensor([1]), max_new_tokens=3).tolist() == [1, 2, 3, 9]


def test_final_proposal_rejection_keeps_prefix_and_adds_correction_without_duplicates():
    decoder = make_decoder({1: 2, 2: 3, 3: 4}, {1: 2, 2: 3, 3: 9})
    assert decoder.generate(torch.tensor([1]), max_new_tokens=3).tolist() == [1, 2, 3, 9]


def test_all_accepted_proposals_append_target_bonus_token():
    decoder = make_decoder(
        {1: 2, 2: 3, 3: 4},
        {1: 2, 2: 3, 3: 4, 4: 5},
        proposal_length=2,
    )
    assert decoder.generate(torch.tensor([1]), max_new_tokens=3).tolist() == [1, 2, 3, 4]


def test_accepted_eos_stops_without_bonus_token():
    decoder = make_decoder({1: 15}, {1: 15}, proposal_length=3, eos_token_id=15)
    assert decoder.generate(torch.tensor([1]), max_new_tokens=8).tolist() == [1, 15]


def test_target_eos_correction_stops_generation():
    decoder = make_decoder({1: 8}, {1: 15}, proposal_length=3, eos_token_id=15)
    assert decoder.generate(torch.tensor([1]), max_new_tokens=8).tolist() == [1, 15]


def test_maximum_generation_limit_truncates_accepted_proposals():
    decoder = make_decoder({1: 2, 2: 3, 3: 4}, {1: 2, 2: 3, 3: 4})
    assert decoder.generate(torch.tensor([1]), max_new_tokens=2).tolist() == [1, 2, 3]


def test_target_logits_align_each_proposal_with_its_preceding_context():
    target = TransitionModel({1: 2, 2: 3, 3: 4, 4: 5})
    verification = verify_draft_tokens(target, torch.tensor([1]), [2, 3, 4])
    assert verification.target_predictions == (2, 3, 4)
    assert verification.bonus_token == 5


def test_rejected_draft_tokens_are_not_retained_and_correction_is_not_duplicated():
    accepted, correction = accept_draft_tokens([2, 8, 7], [2, 9, 7])
    assert accepted == 1
    assert correction == 9
    decoder = make_decoder({1: 2, 2: 8, 8: 7}, {1: 2, 2: 9})
    result = decoder.generate(torch.tensor([1]), max_new_tokens=2).tolist()
    assert result == [1, 2, 9]
    assert result.count(9) == 1
    assert 8 not in result


def test_generation_continues_from_correction_on_the_next_verification_round():
    decoder = make_decoder(
        {1: 2, 2: 8, 8: 3, 9: 3, 3: 4, 4: 5, 5: 6},
        {1: 2, 2: 9, 9: 3, 3: 4, 4: 5, 5: 6},
    )
    assert decoder.generate(torch.tensor([1]), max_new_tokens=6).tolist() == [
        1,
        2,
        9,
        3,
        4,
        5,
        6,
    ]


def test_verification_rejects_empty_proposal_list():
    with pytest.raises(ValueError, match="at least one"):
        verify_draft_tokens(TransitionModel({}), torch.tensor([1]), [])

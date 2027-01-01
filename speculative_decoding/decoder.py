"""Standalone, full-sequence greedy draft-and-verify decoding."""

import argparse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

import torch
from torch import nn

DEFAULT_DRAFT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_TARGET_MODEL = "Qwen/Qwen3-8B"


class TextTokenizer(Protocol):
    def __call__(self, text: str, *, return_tensors: str) -> dict[str, torch.Tensor]: ...

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str: ...


def _model_device(model: nn.Module) -> torch.device | None:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return None


def _eos_ids(eos_token_id: int | Iterable[int] | None) -> frozenset[int]:
    if eos_token_id is None:
        return frozenset()
    if isinstance(eos_token_id, int):
        return frozenset((eos_token_id,))
    return frozenset(int(token_id) for token_id in eos_token_id)


def _next_token_logits(model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
    batched_ids = input_ids.unsqueeze(0)
    output = model(
        input_ids=batched_ids,
        attention_mask=torch.ones_like(batched_ids),
        use_cache=False,
    )
    logits = output.logits
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] != input_ids.numel():
        raise ValueError("causal model must return logits shaped (1, sequence_length, vocabulary)")
    return logits[0, -1]


@torch.inference_mode()
def generate_draft_tokens(
    draft_model: nn.Module,
    prefix_ids: torch.Tensor,
    proposal_length: int,
    *,
    eos_token_ids: frozenset[int] = frozenset(),
) -> list[int]:
    """Generate up to ``proposal_length`` greedy tokens, stopping at EOS."""
    if prefix_ids.ndim != 1 or prefix_ids.numel() == 0:
        raise ValueError("prefix_ids must be a non-empty 1D tensor")
    if proposal_length <= 0:
        raise ValueError("proposal_length must be positive")

    sequence = prefix_ids
    proposals: list[int] = []
    for _ in range(proposal_length):
        token = int(torch.argmax(_next_token_logits(draft_model, sequence)).item())
        proposals.append(token)
        sequence = torch.cat((sequence, sequence.new_tensor([token])))
        if token in eos_token_ids:
            break
    return proposals


@dataclass(frozen=True)
class DraftVerification:
    """Target greedy predictions corresponding to proposals and the bonus token."""

    target_predictions: tuple[int, ...]
    bonus_token: int


@torch.inference_mode()
def verify_draft_tokens(
    target_model: nn.Module,
    prefix_ids: torch.Tensor,
    proposed_tokens: Sequence[int],
) -> DraftVerification:
    """Verify all proposals in one target forward pass.

    Logits at ``prefix_length - 1 + i`` predict proposal ``i``. The final
    position, after all proposals, predicts the bonus token.
    """
    if prefix_ids.ndim != 1 or prefix_ids.numel() == 0:
        raise ValueError("prefix_ids must be a non-empty 1D tensor")
    if not proposed_tokens:
        raise ValueError("at least one proposed token is required")

    proposal_tensor = torch.tensor(proposed_tokens, dtype=torch.long, device=prefix_ids.device)
    target_input = torch.cat((prefix_ids, proposal_tensor))
    batched_input = target_input.unsqueeze(0)
    output = target_model(
        input_ids=batched_input,
        attention_mask=torch.ones_like(batched_input),
        use_cache=False,
    )
    logits = output.logits
    if logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] != target_input.numel():
        raise ValueError("causal model must return logits shaped (1, sequence_length, vocabulary)")

    first_prediction_position = prefix_ids.numel() - 1
    proposal_logits = logits[
        0, first_prediction_position : first_prediction_position + len(proposed_tokens)
    ]
    target_predictions = tuple(torch.argmax(proposal_logits, dim=-1).tolist())
    bonus_position = first_prediction_position + len(proposed_tokens)
    bonus_token = int(torch.argmax(logits[0, bonus_position]).item())
    return DraftVerification(target_predictions, bonus_token)


def accept_draft_tokens(
    proposed_tokens: Sequence[int], target_predictions: Sequence[int]
) -> tuple[int, int | None]:
    """Return the matching prefix length and its target correction, if rejected."""
    if len(proposed_tokens) == 0 or len(proposed_tokens) != len(target_predictions):
        raise ValueError("proposals and target predictions must have the same non-zero length")
    for index, (proposed, target) in enumerate(zip(proposed_tokens, target_predictions)):
        if proposed != target:
            return index, int(target)
    return len(proposed_tokens), None


@dataclass(frozen=True)
class SpeculativeDecodingConfig:
    """Model-loading and generation options for the standalone CLI."""

    draft_model_name: str = DEFAULT_DRAFT_MODEL
    target_model_name: str = DEFAULT_TARGET_MODEL
    proposal_length: int = 5
    max_new_tokens: int = 128
    eos_token_id: int | tuple[int, ...] | None = None
    device: str = "auto"
    dtype: torch.dtype | str = "auto"
    local_files_only: bool = False

    def __post_init__(self) -> None:
        if self.proposal_length <= 0:
            raise ValueError("proposal_length must be positive")
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")


class SpeculativeDecoder:
    """Greedy speculative decoding over independent Hugging Face causal models."""

    def __init__(
        self,
        draft_model: nn.Module,
        target_model: nn.Module,
        *,
        proposal_length: int = 5,
        eos_token_id: int | Iterable[int] | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if proposal_length <= 0:
            raise ValueError("proposal_length must be positive")
        self.draft_model = draft_model.eval()
        self.target_model = target_model.eval()
        self.proposal_length = proposal_length

        if device is None:
            device = _model_device(target_model) or _model_device(draft_model)
        self.device = torch.device(device) if device is not None else None
        target_eos = getattr(getattr(target_model, "config", None), "eos_token_id", None)
        self.eos_token_ids = _eos_ids(eos_token_id if eos_token_id is not None else target_eos)

    @classmethod
    def from_pretrained(
        cls, config: SpeculativeDecodingConfig
    ) -> "SpeculativeDecoder":
        """Load the configured draft and target models from Transformers."""
        from transformers import AutoModelForCausalLM

        if config.device == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(config.device)
        load_options = {
            "dtype": config.dtype,
            "local_files_only": config.local_files_only,
        }
        draft_model = AutoModelForCausalLM.from_pretrained(
            config.draft_model_name, **load_options
        ).to(device)
        target_model = AutoModelForCausalLM.from_pretrained(
            config.target_model_name, **load_options
        ).to(device)
        return cls(
            draft_model,
            target_model,
            proposal_length=config.proposal_length,
            eos_token_id=config.eos_token_id,
            device=device,
        )

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        *,
        eos_token_id: int | Iterable[int] | None = None,
    ) -> torch.Tensor:
        """Generate one sequence and return prompt plus generated token IDs."""
        if input_ids.ndim == 2:
            if input_ids.shape[0] != 1:
                raise ValueError("standalone speculative decoding supports batch size one")
            input_ids = input_ids[0]
        if input_ids.ndim != 1 or input_ids.numel() == 0:
            raise ValueError("input_ids must contain one non-empty prompt")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")

        device = self.device or input_ids.device
        sequence = input_ids.to(device=device, dtype=torch.long).clone()
        eos_ids = self.eos_token_ids if eos_token_id is None else _eos_ids(eos_token_id)
        generated_count = 0

        while generated_count < max_new_tokens:
            remaining = max_new_tokens - generated_count
            proposals = generate_draft_tokens(
                self.draft_model,
                sequence,
                min(self.proposal_length, remaining),
                eos_token_ids=eos_ids,
            )
            verification = verify_draft_tokens(self.target_model, sequence, proposals)
            accepted_count, correction_token = accept_draft_tokens(
                proposals, verification.target_predictions
            )

            if accepted_count:
                accepted = torch.tensor(proposals[:accepted_count], device=device, dtype=torch.long)
                sequence = torch.cat((sequence, accepted))
                generated_count += accepted_count
                if int(accepted[-1].item()) in eos_ids or generated_count == max_new_tokens:
                    break

            if correction_token is not None:
                sequence = torch.cat((sequence, sequence.new_tensor([correction_token])))
                generated_count += 1
                if correction_token in eos_ids or generated_count == max_new_tokens:
                    break
                continue

            if proposals[-1] in eos_ids:
                break
            if generated_count < max_new_tokens:
                sequence = torch.cat((sequence, sequence.new_tensor([verification.bonus_token])))
                generated_count += 1
                if verification.bonus_token in eos_ids:
                    break

        return sequence

    @torch.inference_mode()
    def generate_text(self, prompt: str, tokenizer: TextTokenizer, max_new_tokens: int) -> str:
        """Tokenize a prompt, generate, and decode the complete text."""
        encoded = tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"]
        if self.device is not None:
            input_ids = input_ids.to(self.device)
        output_ids = self.generate(input_ids, max_new_tokens)
        return tokenizer.decode(output_ids.tolist(), skip_special_tokens=True)


def _parse_dtype(value: str) -> torch.dtype | str:
    return {
        "auto": "auto",
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--draft-model", default=DEFAULT_DRAFT_MODEL)
    parser.add_argument("--target-model", default=DEFAULT_TARGET_MODEL)
    parser.add_argument("--proposal-length", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    config = SpeculativeDecodingConfig(
        draft_model_name=args.draft_model,
        target_model_name=args.target_model,
        proposal_length=args.proposal_length,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        dtype=_parse_dtype(args.dtype),
    )
    decoder = SpeculativeDecoder.from_pretrained(config)
    tokenizer = AutoTokenizer.from_pretrained(config.target_model_name)
    print(decoder.generate_text(args.prompt, tokenizer, config.max_new_tokens))


if __name__ == "__main__":
    main()

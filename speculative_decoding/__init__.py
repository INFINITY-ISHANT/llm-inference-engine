"""Standalone greedy speculative decoding prototype."""

from speculative_decoding.decoder import (
    DraftVerification,
    SpeculativeDecoder,
    SpeculativeDecodingConfig,
    accept_draft_tokens,
    generate_draft_tokens,
    verify_draft_tokens,
)

__all__ = [
    "DraftVerification",
    "SpeculativeDecoder",
    "SpeculativeDecodingConfig",
    "accept_draft_tokens",
    "generate_draft_tokens",
    "verify_draft_tokens",
]

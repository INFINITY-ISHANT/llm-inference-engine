"""Optional local-checkpoint integration test for Qwen speculative decoding."""

import os

import pytest

torch = pytest.importorskip("torch")

from speculative_decoding import SpeculativeDecoder, SpeculativeDecodingConfig


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Qwen integration requires CUDA")
def test_qwen_speculative_output_matches_target_greedy_decoding():
    transformers = pytest.importorskip("transformers")
    draft_name = os.environ.get("QWEN_DRAFT_MODEL", "Qwen/Qwen3-0.6B")
    target_name = os.environ.get("QWEN_TARGET_MODEL", "Qwen/Qwen3-8B")
    config = SpeculativeDecodingConfig(
        draft_model_name=draft_name,
        target_model_name=target_name,
        proposal_length=3,
        max_new_tokens=4,
        device="cuda",
        dtype=torch.float16,
        local_files_only=True,
    )
    try:
        decoder = SpeculativeDecoder.from_pretrained(config)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            target_name, local_files_only=True
        )
    except OSError as error:
        pytest.skip(f"Qwen checkpoints are not available locally: {error}")

    input_ids = tokenizer("A short deterministic test.", return_tensors="pt")["input_ids"].to("cuda")
    actual = decoder.generate(input_ids, config.max_new_tokens)
    expected = input_ids[0].clone()
    eos_ids = decoder.eos_token_ids
    for _ in range(config.max_new_tokens):
        batched_expected = expected.unsqueeze(0)
        with torch.inference_mode():
            logits = decoder.target_model(
                input_ids=batched_expected,
                attention_mask=torch.ones_like(batched_expected),
                use_cache=False,
            ).logits
        token = int(torch.argmax(logits[0, -1]).item())
        expected = torch.cat((expected, expected.new_tensor([token])))
        if token in eos_ids:
            break
    assert torch.equal(actual, expected)

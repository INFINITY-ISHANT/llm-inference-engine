"""Optional Qwen3 integration gate for the paged model runner.

Run explicitly with ``QWEN3_TEST_MODEL=Qwen/Qwen3-0.6B`` or
``QWEN3_TEST_MODEL=Qwen/Qwen3-8B`` on a GPU where the weights are cached.
"""

import os

import pytest
import torch

from engine.block_manager import BlockManager
from engine.engine import Engine
from engine.model_runner import ModelRunner


MODEL_NAME = os.environ.get("QWEN3_TEST_MODEL")
pytestmark = [
    pytest.mark.skipif(not MODEL_NAME, reason="set QWEN3_TEST_MODEL to run the cached model gate"),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="Qwen3 model integration requires CUDA"),
]


def test_paged_runner_prefill_and_decode_match_huggingface():
    from transformers import AutoModelForCausalLM

    torch.manual_seed(23)
    hf = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float32, local_files_only=True
    ).to("cuda").eval()
    runner = ModelRunner(
        num_blocks=8,
        page_size=16,
        dtype=torch.float32,
        device="cuda",
        model=hf,
    )

    prompts = [
        torch.randint(0, hf.config.vocab_size, (5,), device="cuda"),
        torch.randint(0, hf.config.vocab_size, (18,), device="cuda"),
    ]
    lengths = [prompt.numel() for prompt in prompts]
    input_ids = torch.cat(prompts)
    positions = torch.cat([torch.arange(length, device="cuda") for length in lengths]).long()
    cu_seqlens = torch.tensor([0, lengths[0], sum(lengths)], device="cuda", dtype=torch.int32)

    blocks = BlockManager(num_blocks=8, page_size=16, device="cuda")
    seq_ids = [101, 102]
    for seq_id, length in zip(seq_ids, lengths):
        blocks.allocate(seq_id, length)
    slot_mapping = torch.cat([blocks.slots(seq_id) for seq_id in seq_ids])
    prefill_logits = runner.prefill(input_ids, positions, cu_seqlens, slot_mapping)
    hf_prefill_logits = torch.cat(
        [hf(prompt.unsqueeze(0), use_cache=False).logits[:, -1] for prompt in prompts], dim=0
    )
    torch.testing.assert_close(prefill_logits, hf_prefill_logits, atol=1e-3, rtol=1e-3)

    last_tokens = prefill_logits.argmax(dim=-1)
    decode_slots = torch.tensor(
        [blocks.append_slot(seq_id) for seq_id in seq_ids], device="cuda", dtype=torch.int64
    )
    context_lens = blocks.context_lens(seq_ids)
    block_tables = blocks.block_tables(seq_ids)
    decode_logits = runner.decode(
        last_tokens,
        context_lens.to(torch.int64) - 1,
        block_tables,
        context_lens,
        decode_slots,
    )
    hf_decode_logits = torch.cat(
        [
            hf(torch.cat((prompt, token.reshape(1))).unsqueeze(0), use_cache=False).logits[:, -1]
            for prompt, token in zip(prompts, last_tokens)
        ],
        dim=0,
    )
    torch.testing.assert_close(decode_logits, hf_decode_logits, atol=1e-3, rtol=1e-3)

    engine = Engine(runner, BlockManager(num_blocks=8, page_size=16, device="cuda"), max_num_seqs=2)
    generated = engine.generate(
        [prompt.cpu().tolist() for prompt in prompts], max_new_tokens=2, stop_on_eos=False
    )
    reference_generated = [
        hf.generate(
            prompt.unsqueeze(0),
            attention_mask=torch.ones_like(prompt.unsqueeze(0)),
            max_new_tokens=2,
            min_new_tokens=2,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=(
                hf.config.eos_token_id[0]
                if isinstance(hf.config.eos_token_id, list)
                else hf.config.eos_token_id
            ),
            use_cache=True,
        )[0, -2:].cpu().tolist()
        for prompt in prompts
    ]
    assert generated == reference_generated

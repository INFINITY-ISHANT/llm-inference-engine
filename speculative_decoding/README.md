# Standalone Greedy Speculative Decoding

This Week 2 prototype implements greedy speculative decoding with two
Hugging Face causal language models. It is intentionally independent of the
inference engine and uses full-sequence PyTorch forwards rather than a KV cache.

## Draft-and-verify flow

1. Starting from the prompt and already emitted tokens, the draft model
   autoregressively proposes up to `proposal_length` greedy tokens.
2. The target model receives the prefix concatenated with all proposals in one
   forward pass.
3. Target logits at each proposal's preceding position predict that proposal.
   The first proposal is compared against the logit at
   `prefix_length - 1`, the final prompt position.
4. The longest matching proposal prefix is accepted. At the first mismatch,
   the mismatching proposal and the remainder of the draft block are discarded;
   the target's greedy prediction at that position is emitted as the correction.
5. If every proposal matches, the target prediction after the final proposal
   is emitted as a bonus token. A proposal or correction equal to EOS ends
   generation, and no path emits beyond `max_new_tokens`.

`verify_draft_tokens` makes the alignment explicit: for a prefix of length
`L`, proposal `i` is checked with target logits at index `L - 1 + i`; the
bonus token comes from index `L - 1 + proposal_count`.

## Setup

Run commands from the repository root. Install a PyTorch build compatible with
the CUDA driver on the machine first if using an NVIDIA GPU, then install the
repository dependencies:

```powershell
python -m pip install -r requirements-dev.txt
```

The prototype uses PyTorch and Hugging Face Transformers. Its default models
are `Qwen/Qwen3-0.6B` for drafting and `Qwen/Qwen3-8B` for target verification.
Transformers downloads model and tokenizer files on the first CLI run unless
they are already cached. Ensure the machine has access to both model repos and
enough disk space for both checkpoints.

On the Prajna cluster, pre-download full repositories on a login node so
tokenizer files and weights are cached (do not run GPU scripts or heavy
`import torch` jobs on `login1`/`login2`):

```bash
hf download Qwen/Qwen3-0.6B
hf download Qwen/Qwen3-8B
```

Compute jobs must see the same Hugging Face cache (`HF_HOME`) used for the
download. If compute nodes have no internet access, set `HF_HUB_OFFLINE=1` in
the batch script.

The target tokenizer is used for the prompt, and the draft and target models
must share the same token-ID space (same tokenizer and `vocab_size`). Use
checkpoints from the same model family, such as `Qwen/Qwen3-0.6B` with
`Qwen/Qwen3-8B` (both `model_type` `qwen3`, `vocab_size` 151,936). Do not mix
different tokenizer families: for example, pairing `Qwen/Qwen3-0.6B` (vocab
151,936) with `Qwen/Qwen3.5-0.8B` (vocab 248,320) crashes with a CUDA
`Indexing.cu` `srcIndex < srcSelectDimSize` assertion as soon as the target
emits a token ID outside the draft's vocabulary. Even in-range IDs refer to
different tokens across tokenizers, and the loader performs no token-ID
mapping or compatibility check. No model download is needed to run the
deterministic CPU unit tests.

## Run the prototype

From the repository root, run the intended draft/target configuration.

Linux / bash (Prajna, WSL2):

```bash
python -m speculative_decoding --prompt "Explain speculative decoding." \
  --draft-model Qwen/Qwen3-0.6B \
  --target-model Qwen/Qwen3-8B \
  --proposal-length 5 --max-new-tokens 64 \
  --device cuda --dtype bf16
```

Windows PowerShell:

```powershell
python -m speculative_decoding --prompt "Explain speculative decoding." `
  --draft-model Qwen/Qwen3-0.6B `
  --target-model Qwen/Qwen3-8B `
  --proposal-length 5 --max-new-tokens 64 `
  --device cuda --dtype bf16
```

The command prints the decoded prompt and generated continuation. To use other
compatible checkpoints, change `--draft-model` and `--target-model`. The
available CLI options are:

| Option | Default | Meaning |
|---|---|---|
| `--prompt` | Required | Text prompt to tokenize and continue |
| `--draft-model` | `Qwen/Qwen3-0.6B` | Hugging Face draft checkpoint |
| `--target-model` | `Qwen/Qwen3-8B` | Hugging Face target checkpoint and tokenizer |
| `--proposal-length` | `5` | Maximum draft tokens proposed per verification |
| `--max-new-tokens` | `128` | Maximum generated tokens |
| `--device` | `auto` | Device such as `cuda`, `cpu`, or `auto` |
| `--dtype` | `auto` | `auto`, `bf16`, `fp16`, or `fp32` |

For `--device`, `auto` selects CUDA when available and CPU otherwise. For
`--dtype`, `auto` passes `dtype="auto"` to `from_pretrained`, which loads the
checkpoint's saved config dtype rather than choosing based on GPU capability
(for Qwen3 checkpoints this is `bfloat16`, even on GPUs without native bf16
support). Choose `--dtype` explicitly for the selected device: `bf16` on
Ampere-or-newer GPUs (such as L40S, A100, H100), `fp16` on GPUs without native
bf16 support (such as T4 or V100), or `fp32` for exact token-match checks.

The current loader places both models on the same device and loads two model
instances, even if both options name the same checkpoint. It does not support
quantization or CPU offload. An 8B model in FP16/BF16 needs roughly 16 GB just
for target weights; budget additional memory for the draft, runtime, and
activations. A GPU around 24 GB is a more practical starting point for the
default pair (the 48 GB L40S on Prajna fits it comfortably). This prototype has
no KV cache, so long prompts also increase memory use.

For CPU-safe algorithm tests:

```bash
python -m pytest -q tests/test_speculative_decoding.py
```

For the optional real-model integration test, set `QWEN_DRAFT_MODEL` and
`QWEN_TARGET_MODEL` to checkpoints already cached on the machine. The test
requires CUDA, loads files locally without downloading (`local_files_only=True`),
and compares speculative output with full-sequence greedy decoding by the
target:

Linux / bash:

```bash
export QWEN_DRAFT_MODEL="Qwen/Qwen3-0.6B"
export QWEN_TARGET_MODEL="Qwen/Qwen3-8B"
python -m pytest -v tests/test_speculative_decoding_hf.py
```

Windows PowerShell:

```powershell
$env:QWEN_DRAFT_MODEL = "Qwen/Qwen3-0.6B"
$env:QWEN_TARGET_MODEL = "Qwen/Qwen3-8B"
python -m pytest -v tests/test_speculative_decoding_hf.py
```

The integration test skips if CUDA is unavailable or if the configured
checkpoints (including their tokenizer files) are not cached locally; run with
`-v` to confirm it reports `passed` rather than `skipped`.

Note that this test hardcodes `dtype=torch.float16`, `proposal_length=3`, and
`max_new_tokens=4`, and asserts exact token equality. Per the repo precision
policy in `AGENTS.md`, exact token-match gates belong in float32: in fp16/bf16,
matmul reduction order depends on tensor shape (verification runs on `L + K`
tokens, reference steps on varying lengths), so a near-tied argmax can
occasionally flip on GPU without indicating a logic bug. For strict exact-match
verification, run in `--dtype fp32` (or `SpeculativeDecodingConfig(dtype=torch.float32)`
in Python) on a GPU with enough memory.

On Prajna, run the CLI and integration tests inside a SLURM GPU job, not on
login nodes. For example, save as `run_spec.sh` in the repository root (adjust
the conda environment activation for your setup):

```bash
#!/bin/bash
#SBATCH -p l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1

cd "$(dirname "$0")"
# conda activate ml
export HF_HUB_OFFLINE=1

python -m speculative_decoding --prompt "Explain speculative decoding." \
  --draft-model Qwen/Qwen3-0.6B \
  --target-model Qwen/Qwen3-8B \
  --proposal-length 5 --max-new-tokens 64 \
  --device cuda --dtype bf16
```

Submit it with `sbatch run_spec.sh`.

The Python API is also available when you need to construct models or tokenizers
yourself:

```python
from transformers import AutoTokenizer
from speculative_decoding import SpeculativeDecoder, SpeculativeDecodingConfig

config = SpeculativeDecodingConfig(
    draft_model_name="Qwen/Qwen3-0.6B",
    target_model_name="Qwen/Qwen3-8B",
    proposal_length=5,
    max_new_tokens=64,
    device="cuda",
    dtype="auto",
)
decoder = SpeculativeDecoder.from_pretrained(config)
tokenizer = AutoTokenizer.from_pretrained(config.target_model_name)
text = decoder.generate_text("Explain speculative decoding.", tokenizer, 64)
```

## Scope and limitations

- Greedy decoding only; sampling-based speculative decoding is not implemented.
- Batch size one; no scheduler or continuous-batching integration.
- Full-sequence forwards with no KV caching; this prototype is for algorithmic
  correctness, not a performance claim.
- No paged KV-cache rollback or integration with the main engine.
- No Triton optimization.
- No EAGLE-specific draft-head integration.
- Draft and target checkpoints must use compatible token IDs/tokenizers (same
  tokenizer and `vocab_size`; no cross-tokenizer ID remapping is performed).

# Project Progress

Last updated: 2026-12-29

## Current repository state

- `main` is checked out at `0359ebe`, synced with `origin/main` before this progress note was added.
- Engine Core & Scheduler was merged in [PR #1](https://github.com/INFINITY-ISHANT/llm-inference-engine/pull/1).
- Triton Attention was merged in [PR #2](https://github.com/INFINITY-ISHANT/llm-inference-engine/pull/2).
- Week 2 engine MVP code and Week 3 attention kernels, tests, and documentation are on `main`.
- Week 1 personal exercise work remains on `ishant/week1` (`f585068`); it is separate from the two merged pod PRs.

## Pod work merged to `main`

### Engine Core & Scheduler pod — Week 2 MVP

The pod added the first reusable serving path under `engine/` and defined the Week 2 gate in [`week2/README.md`](week2/README.md).

- **`engine/block_manager.py`:** owns a fixed pool of page IDs and tracks each sequence's pages and token length. It supports capacity checks, initial allocation, append-slot allocation at page boundaries, single and batched block tables, context-length tensors, logical-token-to-flat-slot conversion, freeing, and rollback. Block 0 is usable; padded table entries are only safe when masked by context length.
- **`engine/attention_reference.py`:** provides a readable PyTorch paged GQA decode reference and a multi-token query-block reference. The multi-token path uses an offset causal rule: query position `i` sees keys through `context_len - q_len + i`, which is needed for future speculative verification.
- **`engine/model_runner.py`:** owns model weights and per-layer paged K/V pools in `(blocks, page_size, kv_heads, head_dim)` layout. Its packed prefill accepts flat token IDs, absolute positions, cumulative sequence boundaries, and slot mappings. It computes independent causal attention within each packed sequence, writes K/V into the pool, and returns last-position logits per prompt. Decode writes the new K/V first, then calls the injected attention function with block tables and context lengths. The default is the PyTorch reference; an attention function with the shared signature can be injected later.
- **Qwen3 details in the runner:** uses config `head_dim`, applies Q/K per-head RMSNorm before RoPE, casts RoPE cos/sin to the activation dtype, and implements the residual, attention output projection, MLP, final norm, and LM head path.
- **`engine/scheduler.py`:** maintains waiting, running, finished, and failed requests. It batches requests that fit for prefill, then schedules one-token decode batches, admits new requests when capacity allows, tracks EOS/max-token completion, and marks requests failed if a decode token cannot reserve a KV slot. The MVP uses one phase per step; it does not combine prefill and decode in one step.
- **`engine/engine.py`:** connects scheduler, block manager, and runner for greedy generation, including packed ragged prompts and decode-loop token selection.
- **Tests:** block-manager tests cover allocation and padding, page-boundary appends, insufficient capacity without partial allocation, reuse after free, rollback and trailing-page reclamation, batch order, and invalid operations. Scheduler tests cover prefill/decode phases, waiting-request admission after blocks are freed, joining an active batch, invalid lifecycle operations, and EOS completion with a fake runner. The optional GPU integration test checks a real Qwen3 runner and engine against Hugging Face.

### Triton Attention pod — Week 3 decode kernels

The pod added both references and Triton kernels, along with adversarial tests and a benchmark driver. The definition of done and local timing record are in [`week3/README.md`](week3/README.md).

- **`engine/attention.py`:** contains pure-PyTorch references for contiguous K/V decode, paged K/V decode, and multi-token paged attention. The decode references favor clarity and expand GQA K/V heads; they are correctness baselines, not optimized serving paths.
- **`engine/kernels/contiguous_attention.py`:** implements contiguous-cache GQA decode. Each Triton program handles one sequence and query head, maps the query head to its KV head, walks context in tiles, and uses running max/sum/output state for numerically stable online softmax.
- **`engine/kernels/paged_attention.py`:** implements the corresponding paged-cache kernel. It resolves logical pages through each sequence's block table, masks tokens beyond context length, groups query heads over KV heads without materializing `repeat_kv`, and uses the same online-softmax update.
- **Call contracts:** reference and kernel decode entry points share the six-argument signature in `INTERFACES.md`. The Triton wrappers require CUDA tensors and validate pool/table shapes, dtype compatibility, and tile size. `block_n` must be a positive power of two because Triton `tl.arange` needs a power-of-two extent.
- **Adversarial coverage:** tests include singleton and mixed batches, context length 1, page-size boundaries and ragged lengths (including 15/16/17 and 63/64/65), shuffled physical pages, GQA, head dimensions 64 and 128, fp32 and bf16, and tile widths 16/32/64. They compare against fp32 references with dtype-specific tolerances and check contiguous/paged parity on the same KV data.
- **Benchmark driver:** `week3/benchmark_attention.py` measures contiguous and paged kernels for batch sizes 1 and 8 at contexts 64, 256, 1024, and 4096, with configurable dtype, warmup, and iteration count. It reports GPU and dtype. The recorded measurements are local kernel timings only; they do not establish end-to-end serving speed or a universal winner.
- **Integration boundary:** the engine runner still defaults to the PyTorch reference. The constructor accepts an injected function with the same paged-decode signature, but an end-to-end generation run with the Triton function injected has not been recorded yet. Kernel injection into the runner is follow-on integration/performance work, not part of the Week 2 reference gate.

## Local development environment and commands

- Week 1 and Triton work ran under WSL2 Ubuntu, not native Windows: Python 3.14.4 in `/home/ishant/venvs/llm-week1`, PyTorch `2.16.0+cu132`, Triton `3.9.0`, and an NVIDIA GeForce RTX 4060 Laptop GPU.
- The Hugging Face cache used from WSL was `/mnt/c/Users/ishan/.cache/huggingface`.
- For WSL commands launched from PowerShell, use `wsl.exe bash -lc '...'`; Bash `NAME=value command` syntax is not PowerShell syntax.
- Ruff was run from the Windows Conda `ml` environment using `conda run -n ml ruff check .`.
- The Week 1 Triton warmup correctness run passed vector add, fused softmax, online softmax (including multi-tile and large-logit rows), and paged gather. Its benchmark reported vector-add bandwidth of 214.6 GB/s for PyTorch and 229.6 GB/s for Triton. The script's softmax table is not reproduced here because its full run metadata was not retained.

## Verified checks

### On merged `main`

- Qwen3-0.6B integration test passed: `1 passed in 17.50s`.
- The test used float32 and compared runner prefill/decode logits and greedy generation with Hugging Face.
- The full combined test suite and Ruff have not yet been rerun after the pod merges.

### On pod branches before merge

- Engine Core & Scheduler: `pytest -q` reported `15 passed, 1 skipped`; Ruff passed.
- Engine Core & Scheduler: cached Qwen3-0.6B integration gate reported `1 passed`.
- Triton Attention: GPU tests reported `58 passed, 1 warning`; Ruff passed. The warning is Triton 3.9's notice about the future default for FP fusion.
- Attention benchmark was recorded in [`week3/README.md`](week3/README.md). It used an NVIDIA GeForce RTX 4060 Laptop GPU, fp32, 5 warmups, and 30 timed calls per case. These are local kernel timings, not end-to-end engine performance.
- The attention benchmark result table and command are preserved in `week3/README.md`; results should only be compared across identical hardware and dtype settings.

### Week 1 measurements previously reported

Naive baseline, torch.bfloat16:

| Prompt tokens | TTFT (ms) | Decode (tok/s) | Last step (ms) |
|---:|---:|---:|---:|
| 64 | 18.92 | 33.85 | 55.77 |
| 256 | 53.33 | 23.37 | 42.46 |
| 1024 | 69.30 | 13.34 | 73.53 |
| 2048 | 144.97 | 3.18 | 692.22 |

KV-cached baseline, torch.bfloat16:

| Prompt tokens | TTFT (ms) | Decode (tok/s) |
|---:|---:|---:|
| 64 | 30.16 | 36.22 |
| 256 | 31.99 | 40.95 |
| 1024 | 65.42 | 45.53 |
| 2048 | 145.60 | 48.45 |
| 4096 | 360.81 | 46.15 |

Triton warmup reported vector-add bandwidth of 214.6 GB/s for PyTorch and 229.6 GB/s for Triton. The softmax bandwidth table is in the original terminal output; it was not added here because the full benchmark metadata was not recorded alongside it.

## Issues encountered and outcomes

- **CUDA OOM during the naive long-context baseline:** the GPU reported 0 bytes free while trying to allocate about 1.25 GB. This was memory pressure, not a Python path or Triton compilation error. The later baseline run completed through 2048 prompt tokens; the KV-cached run completed through 4096.
- **Wrong baseline script path:** running from inside `week1` while specifying `week1/week1/01_baseline.py` produced a file-not-found error. Run from the repository root with `python week1/01_baseline.py`.
- **uv environment path did not exist:** `.venv/bin/python` was not a created environment. A WSL environment was created at `/home/ishant/venvs/llm-week1` and used for Triton work.
- **NumPy warning:** the WSL environment initially lacked NumPy; NumPy was installed and the CUDA/Triton checks continued.
- **Triton initially reported missing `Python.h`:** a later check found `/usr/include/python3.14/Python.h`, and the correctness command then passed all four warmup exercises. No source-code workaround was needed.
- **uv hardlink warning:** uv fell back to copying files because hardlinks were unavailable across filesystems. This was a performance warning, not an install failure.
- **Ruff absent from WSL venv:** `python -m ruff` was unavailable there; `conda run -n ml ruff check .` passed from PowerShell.
- **Bash environment assignments pasted into PowerShell:** PowerShell treated `NAME=value` as commands. The working form for the 0.6B WSL test was:
  ```powershell
  wsl.exe bash -lc 'cd /mnt/c/Users/ishan/Desktop/llm-inference-engine && HF_HOME=/mnt/c/Users/ishan/.cache/huggingface HF_HUB_OFFLINE=1 QWEN3_TEST_MODEL=Qwen/Qwen3-0.6B /home/ishant/venvs/llm-week1/bin/python -m pytest -q tests/test_model_runner_integration.py'
  ```
- **Prajna SSH is still unresolved:** SSH to the configured Prajna hostname timed out on port 22. A connectivity check to the login address returned `DestinationHostUnreachable` through the local adapter, including while on IITB Wi-Fi. VPN was already connected. This appears to be a network route or endpoint reachability issue; it is not an SSH password/key rejection. Troubleshooting is paused.

## Remaining Week 2 work

1. Run the full combined `pytest -q` suite on merged `main` and run `ruff check .`.
2. Complete the Qwen3-8B float32 integration gate on an approved Prajna GPU node. Run GPU work through SLURM, not on the login node.
3. Add the actual 8B test result and GPU model to the Week 2 completion record. Until that gate runs, Week 2 is not fully signed off.

The Qwen3-0.6B gate is complete. Attention kernel integration and performance work beyond the Week 3 pod deliverables are separate from the Week 2 MVP gate.

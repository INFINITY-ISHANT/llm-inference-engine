# AGENTS.md - Instructions for this Repository

Project: **High-Throughput LLM Inference Engine (From Scratch)**. We are building a fast, single-GPU LLM inference engine in PyTorch + Triton for `Qwen/Qwen3-8B`, using `Qwen/Qwen3-0.6B` for debugging. The six-week roadmap PDF is the baseline for the schedule, pod responsibilities, and weekly gates. See `README.md` for the project overview, `week1/README.md` for checkpoint details, and `INTERFACES.md` for the contracts every module must follow.

## Roadmap authority

- Follow the six-week roadmap PDF for project phases, pod assignments, and weekly deliverables. If its schedule or pod scope differs from the summary in `README.md`, the PDF is the baseline; update `README.md` to match it rather than silently changing the plan.
- `INTERFACES.md` remains the source of truth for module signatures, tensor layouts, and technical contracts. Keep the roadmap's deliverables compatible with those interfaces; propose contract changes through the review process in `INTERFACES.md`.
- `AGENTS.md` defines repository workflow, environment, correctness, and contribution rules. It does not reschedule or remove roadmap pod deliverables.

### Week 2 pod deliverables

The Week 2 goal is to lock a complete end-to-end working engine before writing complex kernels. Work proceeds in parallel across pods, each on its own pod-named branch:

- **Engine Core pod:** implement `BlockManager` with fixed-size KV pages (for example, 16 tokens per block), a prefill/decode continuous-batching scheduler, and a clean Qwen3 runner that loads weights from safetensors.
- **Triton Attention pod:** first provide a pure-PyTorch PagedAttention reference so Engine Core runs immediately; then draft the Triton GQA decode-kernel layout.
- **Quantization pod:** build an offline per-channel INT8 (or group-wise INT4) weight quantizer for Qwen3 linear layers and verify that dequantized weights preserve greedy-generation quality.
- **Speculative Decoding pod:** build a standalone PyTorch draft-and-verify prototype using Qwen3-0.6B as draft and Qwen3-8B as target (or an EAGLE head, if available); measure acceptance rate and verify exact distribution matching.
- **Benchmarks & Infra pod:** add automated multi-request tests with mixed prompt lengths and finish times, verifying continuous-batching outputs against single-request outputs.
- **Week 2 gate:** the custom engine serves concurrent requests with paged KV cache and continuous batching, and passes the correctness gates on Qwen3-0.6B and Qwen3-8B. Each pod writes a one-paragraph definition of done before the week and reports its gate evidence.

## Repo layout

- `week1/01_baseline.py` - naive autoregressive loop (no KV cache), TTFT / per-step latency sweep over prompt lengths 64 to 4096
- `week1/02_kv_cache.py` - Part A cached loop, Part B `StaticKVCache` + offset-masked GQA attention, Part C your own Qwen3 forward pass
- `week1/03_triton_warmup.py` - Triton vector add, fused softmax, online softmax, paged gather
- `engine/` - reusable library code (model runner, KV cache, block manager, scheduler, kernels). Modules here must have importable names (no leading digits).
- `week1/` scripts are thin drivers and learning skeletons. Once a piece is finished, move the reusable part into `engine/` and import it from there.
- `tests/` - pytest suite. Any function with a correctness gate in a script should also have a test here.
- Week 2 Engine Core and Triton Attention work is merged; Quantization, Speculative Decoding, and Benchmarks & Infra Week 2 deliverables remain separate pod work. Follow the roadmap PDF for later-week scope and sequencing.

## Environment and commands

- **Platform:** **Linux** (local Linux/WSL2 with an NVIDIA GPU, free Google Colab T4 for Week 1, or the Prajna GPU cluster for Weeks 2-6). Triton has no official native-Windows support, so do not develop on native Windows.
- **Week 1 (local / Colab):**
  - Local Linux/WSL2 (6+ GB VRAM): install PyTorch matching local CUDA (`https://pytorch.org/get-started/locally/`), then `pip install -r requirements-dev.txt`.
  - Google Colab (T4 15 GB): keep Colab's preinstalled CUDA PyTorch and Triton; install only `"transformers>=4.56.0" accelerate safetensors huggingface_hub pytest ruff`.
  - Run checkpoints from the repo root: `python week1/01_baseline.py`, `python week1/02_kv_cache.py`, `python week1/03_triton_warmup.py`.
  - `01_baseline.py` and `02_kv_cache.py` accept `--dtype auto|bf16|fp16` (default `auto`), which picks `bfloat16` on Ampere+ GPUs and `float16` on GPUs without native bf16 (such as Colab T4).
- **Weeks 2-6 (Prajna cluster workflow):**
  - Target partitions: L40S 48 GB (`l40`) for daily iteration, `dgx` or `gh200` for final benchmarks. Install PyTorch CUDA 12.8 wheels (`cu128`) in the `ml` Conda environment, then `pip install -r requirements-dev.txt`.
  - Keep `vllm` in a **separate** Conda environment (`conda create -n vllm python=3.11`). Do not install `vllm` into `ml` because it pins older PyTorch/CUDA versions.
  - Do not run `import torch` or GPU scripts on Prajna login nodes (`login1`/`login2`): login nodes have no GPUs and heavy imports stall on Lustre. Pre-download weights on the login node (`hf download Qwen/Qwen3-0.6B`) and submit GPU jobs via `sbatch -p l40 --qos=l40 --gres=gpu:1`.
- Verify the GPU before running benchmarks:
  `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
- `python week1/02_kv_cache.py --only-part-b` runs the pure-tensor unit tests and is allowed to run on CPU. Everything else needs a CUDA GPU (except `TRITON_INTERPRET=1` debugging in `03_triton_warmup.py`, which uses tiny shapes and falls back to CPU if no GPU is present). Do not "fix" GPU scripts by forcing CPU for normal runs.
- First run downloads `Qwen/Qwen3-0.6B` from Hugging Face (~1.5 GB in fp16/bf16). `hf_cache/`, `*.safetensors`, `results/`, and `logs/` are gitignored. Never commit weights, logs, or CSVs.
- Tests: `pytest -q`. Lint: `ruff check .`. Both must pass before a PR is merged.

## Conventions and gotchas

- Default model for local work is `Qwen/Qwen3-0.6B`. `Qwen3-8B` is used at the Week 2 end-to-end gate, as the speculative-decoding target, and for final benchmarks; use it for quantization validation wherever required by the roadmap. Everything else runs on 0.6B.
- **Precision policy.** Exact token-match gates run in **float32**. In bfloat16/float16, matmul reduction order depends on tensor shape, so two correct implementations can flip a near-tied argmax. In half precision we compare logits with a tolerance and report the first divergence index; we do not assert on exact tokens. This also applies to "continuous batching output equals single-request output".
- Greedy decoding (`torch.argmax`) only in correctness paths. Do not switch to sampling there.
- Reference generation must use `min_new_tokens=max_new_tokens`, an explicit `attention_mask`, and cleared sampling flags (`temperature=None, top_p=None, top_k=None`) so it never stops early at EOS and does not spam warnings on Qwen3's default generation config.
- Time GPU code with `torch.cuda.Event(enable_timing=True)` and a single `torch.cuda.synchronize()` at the end. Wall-clock `time.time()` around async CUDA calls is wrong. Warm up at each shape before timing.
- Use `dtype=` (not the deprecated `torch_dtype=`) in `from_pretrained`.
- Causal masks must be offset by the cached length (`torch.tril(..., diagonal=past_len)`). Chunked prefill and speculative verification both run `q_len > 1` on a non-empty cache.
- **Qwen3 architecture specifics:**
  - Read `head_dim` from `config.head_dim`; never assume `hidden_size // num_heads` (for Qwen3-0.6B, `hidden_size=1024` and `num_heads=16`, yet `head_dim=128`).
  - Qwen3 applies per-head RMSNorm to Q and K (`q_norm`, `k_norm`) right before RoPE. Do not omit it in custom forward passes.
  - Cast float32 RoPE `cos`/`sin` slices to `x.dtype` inside `apply_rope` so half-precision paths do not upcast or hit dtype mismatches.
- GQA: do not materialize `repeat_kv` copies in decode paths. Group the query heads instead. Qwen3-0.6B has 16 query heads, 8 KV heads, 28 layers.
- Every Triton kernel gets a pure-PyTorch reference implementation. The engine must run end to end with the reference; the kernel replaces it behind the same signature. Kernel tests compare to an **fp32** reference, and must include adversarial cases: context length 1, lengths not divisible by the page size, shuffled physical pages, mixed-length batches.
- Keep hardware/benchmark claims honest: report GB/s, TTFT, tokens/sec as printed by the scripts, and name the GPU model and dtype in PR descriptions. Never compare numbers across different GPUs.

## Working style

- Make focused changes. Keep the `TODO` blocks, the built-in checks, and the argparse CLIs of the learning skeletons intact when editing them.
- Do not add dependencies to `requirements.txt` without agreement from the leads. Anything new must work with torch>=2.5, triton>=3.0.
- Branching: personal solutions to skeleton exercises live on personal branches. Only one reference solution per exercise is merged to `main`, via PR, with a reviewer from a different pod.
- When benchmarking or timing changes, re-run the relevant checkpoint and paste the real output numbers into the PR.
- Large artifacts (weights, traces, logs, results CSVs) are gitignored. Keep it that way.
- Each pod writes a one-paragraph "definition of done" per week before the week starts. The Friday gate is a checklist against that paragraph.

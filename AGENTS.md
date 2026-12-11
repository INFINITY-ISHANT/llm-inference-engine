# AGENTS.md - Instructions for this Repository

Project: **High-Throughput LLM Inference Engine (From Scratch)**. We are building a fast, single-GPU LLM inference engine in PyTorch + Triton for `Qwen/Qwen3-8B`, using `Qwen/Qwen3-0.6B` for debugging. See `README.md` for the roadmap (Weeks 1-6), `week1/README.md` for checkpoint details, and `INTERFACES.md` for the contracts every module must follow.

If anything in the older 6-week roadmap PDF conflicts with `README.md`, `AGENTS.md`, or `INTERFACES.md`, follow the Markdown files as the source of truth.

## Repo layout

- `week1/01_baseline.py` - naive autoregressive loop (no KV cache), TTFT / per-step latency sweep over prompt lengths 64 to 4096
- `week1/02_kv_cache.py` - Part A cached loop, Part B `StaticKVCache` + offset-masked GQA attention, Part C your own Qwen3 forward pass
- `week1/03_triton_warmup.py` - Triton vector add, fused softmax, online softmax, paged gather
- `engine/` - reusable library code (model runner, KV cache, block manager, scheduler, kernels). Modules here must have importable names (no leading digits).
- `week1/` scripts are thin drivers and learning skeletons. Once a piece is finished, move the reusable part into `engine/` and import it from there.
- `tests/` - pytest suite. Any function with a correctness gate in a script should also have a test here.
- Weeks 2-6 (scheduler, PagedAttention kernel, CUDA graphs, W8A16 quantization, draft-model speculative decoding, vLLM benchmarks) are planned, not started.

## Environment and commands

- Platform: **Linux** (Prajna GPU cluster: L40S 48 GB on the `l40` partition for daily iteration, `dgx` or `gh200` for final benchmarks; or WSL2 on Windows). Triton has no official native-Windows support, so do not develop on native Windows.
- Install PyTorch matching the cluster CUDA driver first (on Prajna: CUDA 12.8 wheels via `https://download.pytorch.org/whl/cu128`), then `pip install -r requirements.txt`. For tests and lint: `pip install -r requirements-dev.txt`.
- Keep `vllm` in a **separate** Conda environment (`conda create -n vllm python=3.11`). Do not install `vllm` into the main `ml` environment because it pins older PyTorch/CUDA versions that can downgrade or break `cu128` installs.
- **Prajna cluster workflow:**
  - Do not run `import torch` or GPU scripts directly on login nodes (`login1`/`login2`): login nodes have no GPUs and heavy Python imports can stall on Lustre.
  - Pre-download model weights on the login node into `$HF_HOME` so compute jobs run offline cleanly:
    `hf download Qwen/Qwen3-0.6B`
  - Submit GPU jobs via SLURM from the repo root, for example:
    ```bash
    mkdir -p logs
    sbatch -p l40 --qos=l40 --gres=gpu:1 --time=00:30:00 --output=logs/%j.out \
      --wrap='source ~/miniconda3/etc/profile.d/conda.sh && conda activate ml && python week1/01_baseline.py --step-csv results/naive_steps.csv'
    ```
- Verify the GPU inside a compute job before running benchmarks:
  `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
- Run checkpoints from the repo root (inside a SLURM GPU job on Prajna): `python week1/01_baseline.py`, `python week1/02_kv_cache.py`, `python week1/03_triton_warmup.py`.
- `python week1/02_kv_cache.py --only-part-b` runs the pure-tensor unit tests and is allowed to run on CPU. Everything else needs a CUDA GPU. Do not "fix" GPU scripts by forcing CPU.
- Debug Triton kernels with `TRITON_INTERPRET=1` (slow Python interpreter, supports print and breakpoints). `03_triton_warmup.py` automatically switches to tiny shapes and skips benchmarks when `TRITON_INTERPRET=1` is set; you can also pass `--only-correctness --tiny`.
- First download of `Qwen/Qwen3-0.6B` from Hugging Face is ~1.5 GB in bf16. `hf_cache/`, `*.safetensors`, `results/`, and `logs/` are gitignored. Never commit weights, logs, or CSVs.
- Tests: `pytest -q`. Lint: `ruff check .`. Both must pass before a PR is merged.

## Conventions and gotchas

- Default model for local work is `Qwen/Qwen3-0.6B`. `Qwen3-8B` is used at the Week 2 end-to-end gate, the Week 4 quantization gate, and for the final Week 6 benchmarks. Everything else runs on 0.6B.
- **Precision policy.** Exact token-match gates run in **float32**. In bfloat16, matmul reduction order depends on tensor shape, so two correct implementations can flip a near-tied argmax. In bf16 we compare logits with a tolerance and report the first divergence index; we do not assert on exact tokens. This also applies to "continuous batching output equals single-request output".
- Greedy decoding (`torch.argmax`) only in correctness paths. Do not switch to sampling there.
- Reference generation must use `min_new_tokens=max_new_tokens`, an explicit `attention_mask`, and cleared sampling flags (`temperature=None, top_p=None, top_k=None`) so it never stops early at EOS and does not spam warnings on Qwen3's default generation config.
- Time GPU code with `torch.cuda.Event(enable_timing=True)` and a single `torch.cuda.synchronize()` at the end. Wall-clock `time.time()` around async CUDA calls is wrong. Warm up at each shape before timing.
- Use `dtype=` (not the deprecated `torch_dtype=`) in `from_pretrained`.
- Causal masks must be offset by the cached length (`torch.tril(..., diagonal=past_len)`). Chunked prefill and speculative verification both run `q_len > 1` on a non-empty cache.
- **Qwen3 architecture specifics:**
  - Read `head_dim` from `config.head_dim`; never assume `hidden_size // num_heads` (for Qwen3-0.6B, `hidden_size=1024` and `num_heads=16`, yet `head_dim=128`).
  - Qwen3 applies per-head RMSNorm to Q and K (`q_norm`, `k_norm`) right before RoPE. Do not omit it in custom forward passes.
  - Cast float32 RoPE `cos`/`sin` slices to `x.dtype` inside `apply_rope` so bfloat16 paths do not upcast or hit dtype mismatches.
- GQA: do not materialize `repeat_kv` copies in decode paths. Group the query heads instead. Qwen3-0.6B has 16 query heads, 8 KV heads, 28 layers.
- Every Triton kernel gets a pure-PyTorch reference implementation. The engine must run end to end with the reference; the kernel replaces it behind the same signature. Kernel tests compare to an **fp32** reference, and must include adversarial cases: context length 1, lengths not divisible by the page size, shuffled physical pages, mixed-length batches.
- Keep hardware/benchmark claims honest: report GB/s, TTFT, tokens/sec as printed by the scripts, and name the GPU model in PR descriptions. Never compare numbers across different GPUs.

## Working style

- Make focused changes. Keep the `TODO` blocks, the built-in checks, and the argparse CLIs of the learning skeletons intact when editing them.
- Do not add dependencies to `requirements.txt` without agreement from the leads. Anything new must work with torch>=2.5, triton>=3.0.
- Branching: personal solutions to skeleton exercises live on personal branches. Only one reference solution per exercise is merged to `main`, via PR, with a reviewer from a different pod.
- When benchmarking or timing changes, re-run the relevant checkpoint and paste the real output numbers into the PR.
- Large artifacts (weights, traces, logs, results CSVs) are gitignored. Keep it that way.
- Each pod writes a one-paragraph "definition of done" per week before the week starts. The Friday gate is a checklist against that paragraph.

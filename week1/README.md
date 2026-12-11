# Week 1: Foundations, Profiling, and First Kernels

This folder holds the hands-on checkpoints for Week 1. Each script is a starter skeleton with `TODO` blocks and built-in checks. Finish them in order before moving on to the paged KV cache and scheduler in Week 2.

Default test model: `Qwen/Qwen3-0.6B` (28 layers, 16 query heads, 8 KV heads, `head_dim=128`, ~1.5 GB in bfloat16). Confirm the numbers by printing `model.config`.

## Setup (Prajna Cluster / Linux)

Use Linux (the Prajna cluster or WSL2). On Prajna, use your Conda `ml` environment (do not create a separate `.venv`), and never run GPU scripts or heavy `import torch` checks on the login nodes (`login1`/`login2`) because they have no GPUs and Lustre stalls on large Python imports.

1. Activate your Conda environment and install dev dependencies on the login node:

```bash
conda activate ml
pip install -r requirements-dev.txt
```

2. Pre-download `Qwen/Qwen3-0.6B` into `$HF_HOME` on the login node so SLURM compute jobs run offline cleanly:

```bash
hf download Qwen/Qwen3-0.6B
```

3. Verify PyTorch + GPU inside a short SLURM job (from the repo root):

```bash
mkdir -p logs
sbatch -p l40 --qos=l40 --gres=gpu:1 --time=00:05:00 --output=logs/gpu_check_%j.out \
  --wrap='source ~/miniconda3/etc/profile.d/conda.sh && conda activate ml && python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"'
```

4. Keep `vllm` in a separate Conda environment (`conda create -n vllm python=3.11`) for Week 1 baseline numbers so it does not downgrade PyTorch in `ml`.

## Suggested order and time budget (Days 3-5, plus the Triton ramp)

None of us has written GPU code before, so budget the ramp explicitly:

1. **Triton ramp (about half a day, everyone, before Checkpoint 3):** do the first puzzles of [Triton Puzzles](https://github.com/srush/Triton-Puzzles) and watch the GPU MODE lecture on how GPUs run your code. A Triton kernel is one function describing the work of one "program". The grid launches many programs and each uses `tl.program_id` to pick its tile of data.
2. **Checkpoint 1 and 2 (Part A, B):** pair up. One person writes, one reviews against the TODO comments.
3. **Checkpoint 2 Part C and Checkpoint 3:** the model forward pass (Part C) is on the critical path for Week 2, so at least two people must finish it by Friday.

## Checkpoints

### 1. Naive Baseline and Profiling (`01_baseline.py`)
Goal: build an autoregressive greedy loop **without** KV caching and measure how latency scales with sequence length.

- Naive decode loop that feeds the entire sequence back at every step (`use_cache=False`).
- Accurate GPU timing with CUDA events and one synchronize at the end.
- Per-step latency (not just an average) and a sweep over prompt lengths 64, 256, 1024, 2048, 4096. At short lengths a 0.6B model is limited by kernel launch overhead, so the curve only bends upward at longer lengths. Use `--step-csv results/naive_steps.csv` and plot latency vs step.
- Exact-match gate against Hugging Face runs in float32. In bf16 the script only reports the first divergence index.

```bash
sbatch -p l40 --qos=l40 --gres=gpu:1 --time=00:20:00 --output=logs/baseline_%j.out \
  --wrap='source ~/miniconda3/etc/profile.d/conda.sh && conda activate ml && python week1/01_baseline.py --step-csv results/naive_steps.csv'
```

### 2. Manual KV Cache, GQA Attention and Your Own Qwen3 (`02_kv_cache.py`)
Goal: understand how KV caching changes decode cost, and own the model code you will build the engine on.

- **Part A:** prefill + single-token decode with `past_key_values` (Hugging Face internals). Shows the speedup. Does not test your cache.
- **Part B:** `StaticKVCache` and a GQA attention step that is correct for any `q_len` on any cache length. Tests cover prefill, decode, chunked prefill, and a verification block of 3 tokens, for `head_dim` 64 and 128. Runs on CPU too: `python week1/02_kv_cache.py --only-part-b`.
- **Part C:** your own Qwen3 forward pass (RMSNorm, per-head Q/K norm, RoPE, GQA, SwiGLU) using your cache. Must match Hugging Face logits and float32 greedy tokens.

```bash
sbatch -p l40 --qos=l40 --gres=gpu:1 --time=00:20:00 --output=logs/kv_cache_%j.out \
  --wrap='source ~/miniconda3/etc/profile.d/conda.sh && conda activate ml && python week1/02_kv_cache.py'
```

### 3. Triton Warmup Kernels (`03_triton_warmup.py`)
Goal: write your first GPU kernels, check them against PyTorch, and measure achieved memory bandwidth.

- **Exercise 1:** vector add.
- **Exercise 2:** fused row-wise softmax (irregular `(1823, 781)` shape).
- **Exercise 3:** online softmax with a running max and sum, for rows longer than one tile. Same trick as FlashAttention and Flash-Decoding.
- **Exercise 4 (due end of Week 2):** paged gather that reads through a block table. This is the address math of PagedAttention. If Exercise 4 is still unimplemented during Week 1, the script prints `[SKIP]` and still runs the Week 1 bandwidth benchmarks.

```bash
sbatch -p l40 --qos=l40 --gres=gpu:1 --time=00:15:00 --output=logs/triton_%j.out \
  --wrap='source ~/miniconda3/etc/profile.d/conda.sh && conda activate ml && python week1/03_triton_warmup.py'
```

Useful debugging flags:
- `python week1/03_triton_warmup.py --only-correctness --tiny` (fast correctness pass on small shapes)
- `python week1/03_triton_warmup.py --skip-paged` (skip Exercise 4 explicitly)
- `TRITON_INTERPRET=1 python week1/03_triton_warmup.py` (automatically uses tiny shapes and skips benchmarks so the Python interpreter finishes quickly)

## Week 1 Sign-Off Checklist

- [ ] float32 exact-match gates pass in `01_baseline.py` and `02_kv_cache.py` (Parts A, B and C)
- [ ] A short table in your PR description comparing naive vs. KV-cached TTFT and tokens/sec across prompt lengths 64 to 4096, plus the per-step latency plot, with the exact GPU model named (e.g., NVIDIA L40S)
- [ ] Bandwidth numbers (GB/s) for Triton vector add, fused softmax, and online softmax vs. PyTorch, next to your GPU's peak bandwidth (NVIDIA L40S PCIe: ~864 GB/s)
- [ ] Exercises 1-3 pass, Exercise 4 started
- [ ] Each pod has written its definition of done for Week 2
- [ ] `INTERFACES.md` reviewed and signed off by both tracks

# Week 1: Foundations, Profiling, and First Kernels

This folder holds the hands-on checkpoints for Week 1. Each script is a starter skeleton with `TODO` blocks and built-in checks. Finish them in order before moving on to the paged KV cache and scheduler in Week 2.

**Week 1 does not require Prajna cluster access.** Everything here uses `Qwen/Qwen3-0.6B` (28 layers, 16 query heads, 8 KV heads, `head_dim=128`, ~1.5 GB in fp16/bf16) and runs smoothly on a **free Google Colab T4 GPU (15 GB)** or a **local Linux / WSL2 GPU (6+ GB VRAM)**.

Native Windows is not supported by Triton. If you are on Windows, use **WSL2 (Ubuntu)** or **Google Colab**.

## Setup (Pick One)

### Option A: Google Colab (Free T4 GPU, Easiest)

1. Open a new Colab notebook and switch to GPU: **Runtime -> Change runtime type -> T4 GPU**.
2. Clone the repo and install only the missing packages (keep Colab's preinstalled CUDA PyTorch and Triton so you do not break its CUDA driver match):

```bash
!git clone <YOUR_REPO_URL>
%cd <YOUR_REPO_DIR>
!pip install -q "transformers>=4.56.0" accelerate safetensors huggingface_hub pytest ruff
```

3. Verify the GPU and Triton:

```bash
!python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported())"
```

4. Run the Week 1 scripts directly in notebook cells (`!python week1/01_baseline.py ...`).
   - `Qwen/Qwen3-0.6B` is a public repo, so no Hugging Face token is needed.
   - T4 GPUs do not support native `bfloat16`; `01_baseline.py` and `02_kv_cache.py` default to `--dtype auto`, which automatically selects `float16` on T4 and `bfloat16` on RTX 30xx/40xx/L40S/A100.
   - Tip: save your edited files to Google Drive or push straight to your GitHub branch before the Colab runtime disconnects.

### Option B: Local Linux or WSL2 (NVIDIA GPU, 6+ GB VRAM)

From the repo root inside Linux or WSL2 Ubuntu:

```bash
python3 -m venv .venv && source .venv/bin/activate
# Install PyTorch matching your CUDA version first: https://pytorch.org/get-started/locally/
pip install -r requirements-dev.txt
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### Option C: Prajna Cluster (Optional for Week 1; Used in Weeks 2-6)

If you have a Prajna account, use your Conda `ml` environment (do not create a `.venv`) and never run `import torch` or GPU scripts on `login1`/`login2`:

```bash
# On login node: install dev tools and pre-download weights into $HF_HOME
conda activate ml
pip install -q pytest ruff matplotlib
hf download Qwen/Qwen3-0.6B

# Submit any Week 1 script to an L40S node from the repo root
mkdir -p logs
sbatch -p l40 --qos=l40 --gres=gpu:1 --time=00:20:00 --output=logs/%j.out \
  --wrap='source ~/miniconda3/etc/profile.d/conda.sh && conda activate ml && python week1/01_baseline.py --step-csv results/naive_steps.csv'
```

Keep `vllm` in a separate Conda env (`conda create -n vllm python=3.11`) so it does not downgrade PyTorch in `ml`.

### CPU-Only Checks (No GPU Needed)

Even without a GPU, you can develop and run:
- `python week1/02_kv_cache.py --only-part-b` (pure-tensor `StaticKVCache` + GQA unit tests)
- `TRITON_INTERPRET=1 python week1/03_triton_warmup.py` (debug Triton kernel logic on tiny CPU tensors before running on Colab/GPU)

## Suggested order and time budget (Days 3-5, plus the Triton ramp)

None of us has written GPU code before, so budget the ramp explicitly:

1. **Triton ramp (about half a day, everyone, before Checkpoint 3):** do the first puzzles of [Triton Puzzles](https://github.com/srush/Triton-Puzzles) and watch the GPU MODE lecture on how GPUs run your code. A Triton kernel is one function describing the work of one "program". The grid launches many programs and each uses `tl.program_id` to pick its tile of data.
2. **Checkpoint 1 and 2 (Part A, B):** pair up. One person writes, one reviews against the TODO comments.
3. **Checkpoint 2 Part C and Checkpoint 3:** the model forward pass (Part C) is on the critical path for Week 2, so at least two people must finish it by Friday.

## Checkpoints

Run all commands below from the repo root (prefix with `!` in a Colab cell, or wrap in `sbatch` on Prajna).

### 1. Naive Baseline and Profiling (`01_baseline.py`)
Goal: build an autoregressive greedy loop **without** KV caching and measure how latency scales with sequence length.

- Naive decode loop that feeds the entire sequence back at every step (`use_cache=False`).
- Accurate GPU timing with CUDA events and one synchronize at the end.
- Per-step latency (not just an average) and a sweep over prompt lengths 64, 256, 1024, 2048, 4096. At short lengths a 0.6B model is limited by kernel launch overhead, so the curve only bends upward at longer lengths. Use `--step-csv results/naive_steps.csv` and plot latency vs step.
- Exact-match gate against Hugging Face runs in float32. In half precision (`bf16` on Ampere+, `fp16` on T4 via `--dtype auto`), the script only reports the first divergence index.

```bash
python week1/01_baseline.py --step-csv results/naive_steps.csv
```

### 2. Manual KV Cache, GQA Attention and Your Own Qwen3 (`02_kv_cache.py`)
Goal: understand how KV caching changes decode cost, and own the model code you will build the engine on.

- **Part A:** prefill + single-token decode with `past_key_values` (Hugging Face internals). Shows the speedup. Does not test your cache.
- **Part B:** `StaticKVCache` and a GQA attention step that is correct for any `q_len` on any cache length. Tests cover prefill, decode, chunked prefill, and a verification block of 3 tokens, for `head_dim` 64 and 128. Runs on CPU too: `python week1/02_kv_cache.py --only-part-b`.
- **Part C:** your own Qwen3 forward pass (RMSNorm, per-head Q/K norm, RoPE, GQA, SwiGLU) using your cache. Must match Hugging Face logits and float32 greedy tokens.

```bash
python week1/02_kv_cache.py
```

### 3. Triton Warmup Kernels (`03_triton_warmup.py`)
Goal: write your first GPU kernels, check them against PyTorch, and measure achieved memory bandwidth.

- **Exercise 1:** vector add.
- **Exercise 2:** fused row-wise softmax (irregular `(1823, 781)` shape).
- **Exercise 3:** online softmax with a running max and sum, for rows longer than one tile. Same trick as FlashAttention and Flash-Decoding.
- **Exercise 4 (due end of Week 2):** paged gather that reads through a block table. This is the address math of PagedAttention. If Exercise 4 is still unimplemented during Week 1, the script prints `[SKIP]` and still runs the Week 1 bandwidth benchmarks.

```bash
python week1/03_triton_warmup.py
```

Useful debugging flags:
- `python week1/03_triton_warmup.py --only-correctness --tiny` (fast correctness pass on small shapes)
- `python week1/03_triton_warmup.py --skip-paged` (skip Exercise 4 explicitly)
- `TRITON_INTERPRET=1 python week1/03_triton_warmup.py` (automatically uses tiny shapes, skips benchmarks, and runs on CPU if no GPU is present)

## Week 1 Sign-Off Checklist

- [ ] float32 exact-match gates pass in `01_baseline.py` and `02_kv_cache.py` (Parts A, B and C)
- [ ] A short table in your PR description comparing naive vs. KV-cached TTFT and tokens/sec across prompt lengths 64 to 4096, plus the per-step latency plot, with the exact GPU model and dtype named (e.g., `Tesla T4 fp16`, `RTX 4060 bf16`, or `L40S bf16`)
- [ ] Bandwidth numbers (GB/s) for Triton vector add, fused softmax, and online softmax vs. PyTorch, next to your GPU's peak bandwidth (e.g. Colab T4 ~300 GB/s, RTX 4060 Laptop ~256 GB/s, L40S ~864 GB/s)
- [ ] Exercises 1-3 pass, Exercise 4 started
- [ ] Each pod has written its definition of done for Week 2
- [ ] `INTERFACES.md` reviewed and signed off by both tracks

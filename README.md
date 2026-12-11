# High-Throughput LLM Inference Engine (From Scratch)

Building a fast, single-GPU LLM inference engine from scratch in PyTorch and Triton for `Qwen3-8B` (using `Qwen3-0.6B` for fast local debugging).

Instead of wrapping existing serving frameworks, we implement the core systems primitives ourselves:
- **Paged KV Cache & Continuous Batching** to eliminate memory fragmentation
- **Custom Triton Kernels** for PagedAttention decode and a W8A16 (INT8 weights, bf16 activations) matmul
- **Draft-model Speculative Decoding** (Qwen3-0.6B drafting for Qwen3-8B, greedy verification) to lower single-request latency. EAGLE-style heads are a stretch goal only if a pretrained head exists
- **Benchmarking Suite** measuring numerical correctness against PyTorch and throughput/latency against `vLLM`

## Prerequisites

You do **not** need prior CUDA, Triton, or LLM serving experience. You will pick those up during the project. You will NOT write raw CUDA C++: all GPU kernels are in Triton, and CUDA graphs go through PyTorch.

Before Week 1 starts, you should be comfortable with:
- Writing clean Python and basic PyTorch (tensor indexing, broadcasting, shapes, running a forward pass)
- High-level Transformer mechanics (Q/K/V projections, scaled dot-product attention, causal masking)
- Basic Git (branches, PRs) and navigating a Linux terminal

## Where to Run

- **Week 1 (everyone, no cluster needed):** Runs on any Linux/WSL2 machine with an NVIDIA GPU (6+ GB VRAM) or on a free **Google Colab T4 GPU** (15 GB VRAM). `Qwen/Qwen3-0.6B` uses ~1.5 GB in half precision, and `01_baseline.py` / `02_kv_cache.py` automatically pick `bfloat16` on Ampere+ GPUs and `float16` on Colab T4 (`--dtype auto`). Native Windows is not supported by Triton; Windows users should use WSL2 (Ubuntu) or Colab. See `week1/README.md` for copy-paste setup commands.
- **Weeks 2-6 (cluster runs):** `Qwen3-8B` gates, large-batch sweeps, and official `vLLM` benchmarks run on the Prajna GPU cluster (`l40` / `dgx`). Teammates without cluster access develop on local machines/Colab and open GitHub PRs for cluster verification.

## Quick Refresher (If You Are Rusty on Prereqs)

- **PyTorch & Transformers:** Make sure you can trace exact tensor shapes `(batch, heads, seq_len, head_dim)` through a single causal self-attention block by hand.
- **GPU Basics:** Understand the difference between compute-bound (prefill) and memory-bandwidth-bound (decode) operations.

## Week 1: Foundations, Profiling & First Kernels

The goal of Week 1 is to understand *why* naive LLM generation is slow, measure it ourselves, and write our first working Triton kernels.

### 1. Core Concepts
- [Attention Recap](https://www.youtube.com/watch?v=eo1BZCcFYvI) (focus on Q/K/V projections, causal masking, and the attention matrix)
- [KV cache](https://www.youtube.com/watch?v=C_RnEVRvq7Y) (focus on how it avoids recomputing K/V for every token)
- [High level understanding of inference engine](https://www.youtube.com/watch?v=I2QhfZ0aVmk&t=1521s) (focus on batching, KV cache, and speculative decoding)
- **Why decoding is memory-bound:** Read [Transformer Inference Arithmetic](https://kipply.github.io/blog/transformer-inference-arithmetic/) (focus on KV cache sizing and FLOPs vs. memory bandwidth).
- **How production serving fixes memory waste:** Read the [vLLM PagedAttention blog post](https://vllm.ai/blog/2023-06-20-vllm).
- **How a minimal fast engine is structured:** Skim the codebase of [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm) (~1,200 lines of Python) and the [gpt-fast blog post](https://pytorch.org/blog/accelerating-generative-ai-2/).
- **Intro to GPU programming in Python:** Watch [GPU MODE Lecture 14: Practitioner's Guide to Triton](https://github.com/gpu-mode/lectures) or walk through the first two [Official Triton Tutorials](https://triton-lang.org/main/getting-started/tutorials/) (Vector Addition and Fused Softmax).

### 2. Hands-On Checkpoints (Days 3-5)
All Week 1 tasks live in `week1/` and run on `Qwen/Qwen3-0.6B` (locally on Linux/WSL2 or on Google Colab T4):

1. **Checkpoint 1 (`01_baseline.py`):** Write a naive autoregressive generation loop without KV caching. Measure Time-to-First-Token (TTFT) and tokens/sec across prompt lengths (64, 256, 1024, 2048, 4096 tokens) and verify why latency grows with sequence length (short prompts are launch-overhead-bound and look flat).
2. **Checkpoint 2 (`02_kv_cache.py`):** Implement a manual KV cache in pure PyTorch (pre-allocated buffer, offset causal mask, no-copy GQA), then write your own Qwen3 forward pass on top of it and assert that greedy token IDs match Hugging Face `model.generate()` exactly in float32. Log the speedup.
3. **Checkpoint 3 (`03_triton_warmup.py`):** Write and benchmark Triton kernels (vector add, fused softmax, online softmax) against PyTorch, verifying outputs with `torch.allclose` and calculating achieved GPU memory bandwidth (GB/s). The paged-gather exercise is due by the end of Week 2.

### Week 1 Deliverable
By the end of Week 1, every team member should have:
- A working dev environment (local Linux/WSL2 GPU or Google Colab T4)
- Recorded baseline numbers (naive vs. manual KV cache on `Qwen3-0.6B`, plus `vLLM` baseline logged by the Benchmarks track)
- Working Triton warmup kernels with bandwidth numbers next to your GPU's peak bandwidth

## Roadmap (Weeks 2-6)
- **Week 2:** Model runner, block manager, continuous batching scheduler (MVP)
- **Week 3:** Triton decode-attention kernel on contiguous KV first, then the paged version; numerical verification against the PyTorch reference. The engine keeps running on the PyTorch reference until the kernel passes
- **Week 4:** CUDA Graphs (via `torch.cuda.CUDAGraph`) + W8A16 INT8 matmul kernel (INT4 only if time remains)
- **Week 5:** Draft-model speculative decoding integration + KV block rollback
- **Week 6:** Full `Qwen3-8B` benchmarks against `vLLM` and final write-up

## Ground rules

See `AGENTS.md` for conventions (precision policy, testing, branching) and `INTERFACES.md` for module contracts. Every Triton kernel has a pure-PyTorch reference, and the engine must always run end to end with the reference.

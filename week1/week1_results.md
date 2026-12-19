# Week 1 results (Mihika)

**Hardware:** Google Colab, Tesla T4 (Triton 3.8.0)
**Model:** Qwen/Qwen3-0.6B, 64 new tokens, greedy decoding

## Correctness (float32)

- `01_baseline.py`: PASS, matches Hugging Face greedy output exactly
- `02_kv_cache.py`: Part A PASS, Part B PASS, Part C PASS (max logit difference 7.34e-05, greedy tokens match exactly)
- `03_triton_warmup.py`: Exercises 1-3 PASS
## Naive vs KV cache (Tesla T4, fp16)

| Prompt length | Naive TTFT (ms) | Cached TTFT (ms) | Naive decode (tok/s) | Cached decode (tok/s) | Decode speedup |
|---|---|---|---|---|---|
| 64 | 36.86 | 51.43 | 23.92 | 21.69 | 0.9x |
| 256 | 58.78 | 41.01 | 21.62 | 27.86 | 1.3x |
| 1024 | 96.58 | 107.86 | 9.67 | 28.11 | 2.9x |
| 2048 | 218.27 | 239.17 | 4.22 | 28.13 | 6.7x |
| 4096 | 528.79 | 584.07 | 1.76 | 20.49 | 11.6x |

The cached numbers are from Part A, which uses the Hugging Face cache.

Note: `--dtype auto` picked bf16 on the T4, which was up to about 10x slower, so these runs used `--dtype fp16`.

## Triton bandwidth (Tesla T4, fp32, peak about 300 GB/s)

Vector add (N=16,777,216): PyTorch 244.4 GB/s, Triton 242.5 GB/s

| Columns | Naive softmax | torch.softmax | Fused (Triton) | Online (Triton) |
|---|---|---|---|---|
| 256 | 54.4 | 213.2 | 219.7 | 203.2 |
| 1024 | 57.6 | 212.7 | 227.4 | 204.0 |
| 2048 | 59.3 | 211.6 | 229.9 | 175.5 |
| 4096 | 60.3 | 243.4 | 230.0 | 147.0 |
| 16384 | 61.6 | 168.9 | 230.6 | 128.2 |

Online softmax reads each row twice, so its real traffic is 1.5x the number shown.

## Per-step latency (naive loop, Tesla T4, fp16, one line per prompt length)

![Per-step latency](week1_step_latency.png)

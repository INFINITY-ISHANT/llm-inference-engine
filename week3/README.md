# Week 3: Triton Decode Attention

**Definition of done:** The Triton Attention pod provides contiguous-KV and paged-KV GQA decode kernels behind the shared attention signatures, with pure-PyTorch references and fp32 correctness coverage for singleton and mixed batches, context length 1, page-boundary and ragged lengths, shuffled physical pages, and supported head dimensions. The kernels pass dtype-appropriate comparisons on a CUDA GPU, the paged kernel is replaceable in the model runner without changing its call contract, and the pod records a reproducible local latency sweep with GPU and dtype details. The engine continues to default to the PyTorch reference until the kernel is explicitly selected and verified.

## Checks

- Run `pytest -q tests/test_paged_attention.py tests/test_contiguous_attention.py` on a CUDA GPU.
- Run `ruff check .`.
- Record benchmark setup and measured results in the PR; do not compare numbers across different GPUs.

## Local smoke benchmark

Command: `python -m week3.benchmark_attention --iterations 30 --warmup 5`

Measured on an NVIDIA GeForce RTX 4060 Laptop GPU, fp32, 5 warmups and 30 timed calls per case:

| Batch | Context | Contiguous (ms) | Paged (ms) |
|---:|---:|---:|---:|
| 1 | 64 | 0.0178 | 0.0182 |
| 1 | 256 | 0.0184 | 0.0233 |
| 1 | 1024 | 0.0440 | 0.0619 |
| 1 | 4096 | 0.2040 | 0.2376 |
| 8 | 64 | 0.0193 | 0.0128 |
| 8 | 256 | 0.0357 | 0.0379 |
| 8 | 1024 | 0.3390 | 0.3455 |
| 8 | 4096 | 1.4145 | 1.4104 |

These are local kernel timings from one run, not end-to-end engine performance.

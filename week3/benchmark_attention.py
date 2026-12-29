"""Benchmark contiguous and paged Triton GQA decode kernels."""

import argparse

import torch

from engine.kernels.contiguous_attention import contiguous_attention_decode_triton
from engine.kernels.paged_attention import paged_attention_decode_triton


def _measure_ms(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=("fp32", "bf16", "fp16"), default="fp32")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--contexts", type=int, nargs="+", default=(64, 256, 1024, 4096))
    parser.add_argument("--batches", type=int, nargs="+", default=(1, 8))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("this benchmark requires a CUDA GPU")
    if args.iterations <= 0 or args.warmup < 0:
        parser.error("iterations must be positive and warmup cannot be negative")

    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    device = torch.device("cuda")
    num_q_heads, num_kv_heads, head_dim, page_size = 16, 8, 128, 16
    print(f"GPU: {torch.cuda.get_device_name(device)} | dtype: {args.dtype}")
    print(" batch | context | contiguous (ms) | paged (ms)")
    print("-------+---------+----------------+-----------")

    for batch_size in args.batches:
        for context_len in args.contexts:
            if batch_size <= 0 or context_len <= 0:
                parser.error("batch sizes and context lengths must be positive")
            num_pages = (context_len + page_size - 1) // page_size
            num_blocks = batch_size * num_pages
            q = torch.randn(batch_size, num_q_heads, head_dim, device=device, dtype=dtype)
            k_contiguous = torch.randn(
                batch_size, num_kv_heads, context_len, head_dim, device=device, dtype=dtype
            )
            v_contiguous = torch.randn_like(k_contiguous)
            k_paged = torch.zeros(
                num_blocks, page_size, num_kv_heads, head_dim, device=device, dtype=dtype
            )
            v_paged = torch.zeros_like(k_paged)
            permutation = torch.randperm(num_blocks)
            block_tables = permutation.reshape(batch_size, num_pages).to(
                device=device, dtype=torch.int32
            ).contiguous()
            for seq_idx in range(batch_size):
                for logical_page in range(num_pages):
                    begin = logical_page * page_size
                    end = min(begin + page_size, context_len)
                    physical_page = int(permutation[seq_idx * num_pages + logical_page])
                    k_paged[physical_page, : end - begin] = k_contiguous[seq_idx, :, begin:end].transpose(0, 1)
                    v_paged[physical_page, : end - begin] = v_contiguous[seq_idx, :, begin:end].transpose(0, 1)
            context_lens = torch.full((batch_size,), context_len, device=device, dtype=torch.int32)
            scale = head_dim**-0.5

            contiguous_ms = _measure_ms(
                lambda: contiguous_attention_decode_triton(
                    q, k_contiguous, v_contiguous, context_lens, scale
                ),
                args.warmup,
                args.iterations,
            )
            paged_ms = _measure_ms(
                lambda: paged_attention_decode_triton(
                    q, k_paged, v_paged, block_tables, context_lens, scale
                ),
                args.warmup,
                args.iterations,
            )
            print(f"{batch_size:6d} | {context_len:7d} | {contiguous_ms:14.4f} | {paged_ms:9.4f}")


if __name__ == "__main__":
    main()

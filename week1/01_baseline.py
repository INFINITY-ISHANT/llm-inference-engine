"""Week 1, Checkpoint 1: Naive Autoregressive Decoding Baseline.

Goal:
    Implement a greedy decoding loop WITHOUT KV caching (use_cache=False),
    measure Time-to-First-Token (TTFT), per-step latency and decode throughput
    (tokens/sec), and observe how naive decoding degrades as sequence length grows.

Why per-step latency?
    A single tokens/sec number hides the shape of the curve. On a small model
    and short prompts, every step is dominated by kernel launch overhead, so the
    curve looks flat. The quadratic cost only shows up once the sequence is long
    enough that attention FLOPs dominate. That is why the default sweep goes up
    to 4096 tokens and why we log latency for EVERY step.

Correctness policy (read this, it applies to the whole project):
    - Exact-match gates (torch.equal on token ids) run in float32.
    - In bfloat16/float16 two correct implementations can legitimately differ,
      because different tensor shapes use different reduction orders and
      near-tied logits can flip the argmax. So in half precision we only REPORT
      the first divergence index, we do not assert on it.
    - Greedy decoding (argmax) is used strictly for deterministic testing.
"""

import argparse
import csv
import gc
from pathlib import Path
from typing import List, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


def resolve_half_dtype(choice: str) -> torch.dtype:
    """Pick bfloat16 on Ampere+ GPUs, or float16 on GPUs without native bf16 (e.g. Colab T4)."""
    if choice == "bf16":
        return torch.bfloat16
    if choice == "fp16":
        return torch.float16
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    print("[INFO] GPU does not support native bfloat16 (e.g. Colab T4); using float16 instead.")
    return torch.float16


def _resolve_pad_token_id(model: AutoModelForCausalLM) -> int:
    eos = model.config.eos_token_id
    return eos[0] if isinstance(eos, list) else eos


def make_prompt_ids(tokenizer, target_len: int, device: torch.device) -> torch.Tensor:
    """Create a synthetic prompt of exact token length `target_len`."""
    seed_text = (
        "Explain how GPU memory bandwidth bottlenecks autoregressive LLM decoding. "
    )
    ids = tokenizer.encode(seed_text, add_special_tokens=False)
    repeats = (target_len // len(ids)) + 1
    prompt_ids = (ids * repeats)[:target_len]
    return torch.tensor([prompt_ids], dtype=torch.long, device=device)


@torch.inference_mode()
def naive_greedy_generate(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> Tuple[torch.Tensor, float, float, List[float]]:
    """Run naive greedy decoding with NO KV cache.

    Note: this loop never stops at EOS. It always produces exactly
    `max_new_tokens` tokens, so timings are comparable across prompt lengths.

    Args:
        model: Loaded causal LM on GPU.
        input_ids: Tensor of shape (1, prompt_len).
        max_new_tokens: Number of new tokens to generate.

    Returns:
        generated_ids: Tensor of shape (1, prompt_len + max_new_tokens).
        ttft_ms: Time-to-first-token in milliseconds (first forward pass).
        decode_ms: Total time in milliseconds for the remaining (max_new_tokens - 1) steps.
        step_ms: List of length `max_new_tokens`, latency of every step in ms
            (step_ms[0] == ttft_ms, sum(step_ms[1:]) ~= decode_ms).
    """
    # TODO 1:
    # Implement a greedy decode loop for `max_new_tokens` steps.
    # On EVERY step:
    #   - Pass the entire current sequence into `model(input_ids=cur_ids, use_cache=False)`.
    #   - Take the logits of the last token: `logits[:, -1, :]`.
    #   - Pick the next token with `torch.argmax(..., dim=-1, keepdim=True)`.
    #   - Concatenate the new token onto `cur_ids`.
    #
    # TODO 2:
    # Measure timing accurately on GPU using `torch.cuda.Event(enable_timing=True)`.
    # CUDA calls are ASYNCHRONOUS: python returns before the GPU is done, so
    # time.time() would measure launch time, not execution time.
    #   - Create one (start, end) event pair per step, call `.record()` around
    #     each forward pass, and do a single `torch.cuda.synchronize()` at the
    #     end. Then `start.elapsed_time(end)` gives ms for that step.
    #   - Doing one sync at the end (not one per step) keeps the GPU busy.
    #   - Record `ttft_ms` = step 0 (prefill + first token).
    #   - Record `decode_ms` = sum of steps 1 .. max_new_tokens - 1.

    
    cur_ids = input_ids
    events = [] # One (start, end) event pair per step.

    for _ in range(max_new_tokens):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        logits = model(input_ids=cur_ids, use_cache=False).logits  # (1, seq, vocab)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)  # (1, 1)
        end.record()

        events.append((start, end))
        cur_ids = torch.cat([cur_ids, next_token], dim=-1)

    # ONE sync at the end: wait for every queued kernel, then read the events.
    torch.cuda.synchronize()
    step_ms = [s.elapsed_time(e) for s, e in events]

    ttft_ms = step_ms[0]
    decode_ms = sum(step_ms[1:])
    return cur_ids, ttft_ms, decode_ms, step_ms


def first_divergence(a: torch.Tensor, b: torch.Tensor) -> int:
    """Index of the first position where two 1D token tensors differ, or -1 if equal."""
    n = min(a.numel(), b.numel())
    diff = (a[:n] != b[:n]).nonzero()
    if diff.numel() == 0:
        return -1 if a.numel() == b.numel() else n
    return int(diff[0].item())


@torch.inference_mode()
def reference_generate(
    model: AutoModelForCausalLM, input_ids: torch.Tensor, max_new_tokens: int
) -> torch.Tensor:
    """Hugging Face greedy generation forced to run for exactly max_new_tokens."""
    attention_mask = torch.ones_like(input_ids)
    return model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        min_new_tokens=max_new_tokens,  # do not stop early at EOS
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=_resolve_pad_token_id(model),
        use_cache=True,
    )


@torch.inference_mode()
def verify_against_hf(
    model: AutoModelForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int = 16,
    exact: bool = True,
) -> None:
    """Check that naive_greedy_generate matches Hugging Face greedy output.

    exact=True  (use with a float32 model): assert token-for-token equality.
    exact=False (half-precision model): print the first divergence index only.
    """
    hf_out = reference_generate(model, input_ids, max_new_tokens)
    ours_out, _, _, _ = naive_greedy_generate(model, input_ids, max_new_tokens)

    div = first_divergence(ours_out[0], hf_out[0])
    if exact:
        assert div == -1, (
            f"Mismatch with Hugging Face generate at index {div}!\n"
            f"HF:   {hf_out[0, -max_new_tokens:].tolist()}\n"
            f"Ours: {ours_out[0, -max_new_tokens:].tolist()}"
        )
        print("[PASS] float32: output matches Hugging Face greedy decoding exactly.")
    else:
        dtype = next(model.parameters()).dtype
        status = "identical" if div == -1 else f"first divergence at index {div}"
        print(f"[INFO] {dtype} vs HF: {status} (informational, not asserted).")


def load_model(name: str, dtype: torch.dtype, device: torch.device):
    # `dtype=` replaces the deprecated `torch_dtype=` in recent transformers.
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--prompt-lens", type=int, nargs="+", default=[64, 256, 1024, 2048, 4096]
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp16"],
        default="auto",
        help="Benchmark dtype (auto picks bf16 if supported, else fp16 for GPUs like Colab T4).",
    )
    parser.add_argument(
        "--step-csv",
        type=str,
        default=None,
        help="Optional path (gitignored dir, e.g. results/naive_steps.csv) to dump per-step latency.",
    )
    args = parser.parse_args()

    if args.max_new_tokens < 2:
        parser.error("--max-new-tokens must be >= 2 to measure decode throughput.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Week 1 benchmarks (use Colab T4 or Linux/WSL2 GPU).")

    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # 1) Exact correctness gate in float32 (small model, cheap).
    print(f"Loading {args.model} in float32 for the exact correctness gate...")
    model32 = load_model(args.model, torch.float32, device)
    verify_against_hf(model32, make_prompt_ids(tokenizer, 32, device), 16, exact=True)
    del model32
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Benchmark in half precision (bf16 on Ampere+, fp16 on T4).
    dtype = resolve_half_dtype(args.dtype)
    print(f"\nLoading {args.model} on {torch.cuda.get_device_name(0)} ({dtype})...")
    model = load_model(args.model, dtype, device)
    verify_against_hf(model, make_prompt_ids(tokenizer, 32, device), 16, exact=False)

    print(f"\n--- Naive Baseline (No KV Cache, {dtype}) ---")
    header = (
        f"{'Prompt Len':>10} | {'New Toks':>8} | {'TTFT (ms)':>10} | "
        f"{'Decode (tok/s)':>14} | {'last step (ms)':>14}"
    )
    print(header)
    print("-" * len(header))

    rows = []
    for plen in args.prompt_lens:
        input_ids = make_prompt_ids(tokenizer, plen, device)
        # Warmup at THIS length: first call at a new shape pays one-time costs
        # (allocator growth, kernel selection) that would pollute the numbers.
        naive_greedy_generate(model, input_ids, 2)

        _, ttft_ms, decode_ms, step_ms = naive_greedy_generate(
            model, input_ids, args.max_new_tokens
        )
        decode_tokens = args.max_new_tokens - 1
        tok_per_sec = decode_tokens / (decode_ms / 1000.0) if decode_ms > 0 else float("nan")
        print(
            f"{plen:>10} | {args.max_new_tokens:>8} | {ttft_ms:>10.2f} | "
            f"{tok_per_sec:>14.2f} | {step_ms[-1]:>14.2f}"
        )
        for i, ms in enumerate(step_ms):
            rows.append((plen, i, ms))

    if args.step_csv:
        out = Path(args.step_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["prompt_len", "step", "latency_ms"])
            w.writerows(rows)
        print(f"\nPer-step latency written to {out}. Plot latency vs step for each prompt length.")


if __name__ == "__main__":
    main()

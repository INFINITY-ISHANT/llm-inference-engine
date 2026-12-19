"""Week 1, Checkpoint 3: Triton Warmup Kernels.

Exercises:
    1. Vector add                 (the Triton programming model)
    2. Fused softmax              (one row per program, whole row in SRAM)
    3. Online (tiled) softmax     (running max + running sum, any row length)
    4. Paged gather               (read through a block table: the core trick of PagedAttention)

Exercises 1-3 are required in Week 1. Exercise 4 is due by the end of Week 2.
If Exercise 4 is still unimplemented, correctness prints [SKIP] and Week 1
benchmarks still run. Exercises 3 and 4 are about 80% of the Week 3
PagedAttention decode kernel, so do not skip them long term.

How to think about Triton:
    You write ONE function that describes the work of ONE "program".
    The launch grid says how many programs run, and each program asks
    `tl.program_id(axis)` "which one am I?" to decide which tile of data is its job.
    Inside a program, every value you touch is a whole block (a vector of
    BLOCK_SIZE numbers), not a scalar. So `tl.load(ptr + offsets)` loads
    BLOCK_SIZE elements at once.

Common mistakes (read before debugging for an hour):
    - Forgetting the mask on tl.load/tl.store: reads garbage or crashes on the
      last, partial tile.
    - Python `if` on data values. Use masks (`mask=`, `tl.where`) instead.
    - Forgetting strides: a (rows, cols) tensor is not always contiguous.
    - Using a non power-of-two size in tl.arange (it must be a power of two).
    - Benchmarking without warmup (the first call compiles the kernel).

Debugging tip: run with TRITON_INTERPRET=1 to execute kernels in a slow Python
interpreter where you can use print() and a debugger. When TRITON_INTERPRET=1
is set, this script automatically uses tiny test shapes, skips benchmarks, and
can run on CPU if no CUDA GPU is available.

References:
    - Triton Puzzles (do these first, ~2-3 hours): https://github.com/srush/Triton-Puzzles
    - https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
    - https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
    - Online softmax paper: https://arxiv.org/abs/1805.02867
"""

import argparse
import os

import torch
import triton
import triton.language as tl


def _require_cuda(tensor: torch.Tensor, name: str = "Input") -> None:
    """Enforce CUDA tensors during normal runs; allow CPU when TRITON_INTERPRET=1."""
    if os.environ.get("TRITON_INTERPRET") != "1":
        assert tensor.is_cuda, f"{name} must be on CUDA."


# =============================================================================
# Exercise 1: Vector Addition
# =============================================================================

@triton.jit
def add_kernel(
    x_ptr,
    y_ptr,
    output_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Elementwise output = x + y."""
    # TODO 1:
    # 1. Get the 1D program ID with `pid = tl.program_id(axis=0)`.
    # 2. Compute `offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)`.
    # 3. Create a bounds mask `mask = offsets < n_elements`.
    # 4. Load x and y with `tl.load(..., mask=mask)`.
    # 5. Compute `output = x + y` and write back with `tl.store(..., mask=mask)`.

    pid = tl.program_id(axis=0) 
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)  
    mask = offsets < n_elements  
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(output_ptr + offsets, x + y, mask=mask)


def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Host wrapper that allocates output and launches `add_kernel`."""
    _require_cuda(x, "x")
    _require_cuda(y, "y")
    assert x.shape == y.shape, "Input shapes must match."

    output = torch.empty_like(x)
    n_elements = output.numel()

    # TODO 2:
    # Define `grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)`
    # and launch `add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)`.
    # Do not forget to `return output`.

    
    def grid(meta):
        return (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)

    add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=1024)
    return output


# =============================================================================
# Exercise 2: Fused Row-Wise Softmax
# =============================================================================

def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    """Unfused PyTorch softmax (multiple HBM reads/writes per row)."""
    x_max = x.max(dim=1, keepdim=True)[0]
    z = x - x_max
    numerator = torch.exp(z)
    denominator = numerator.sum(dim=1, keepdim=True)
    return numerator / denominator


@triton.jit
def fused_softmax_kernel(
    input_ptr,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """Compute row-wise softmax with a single HBM read and single HBM write per row.

    Assume one Triton program handles one row, and BLOCK_SIZE >= n_cols (next power of 2).
    """
    # TODO 3:
    # 1. `row_idx = tl.program_id(0)`
    # 2. Compute pointers for this row: `row_start_ptr = input_ptr + row_idx * input_row_stride`
    # 3. Compute `col_offsets = tl.arange(0, BLOCK_SIZE)` and `mask = col_offsets < n_cols`.
    # 4. Load the row with `other=-float("inf")` so masked-out columns do not affect max or exp.
    # 5. Subtract `tl.max(row, axis=0)` for numerical stability.
    # 6. Compute `numerator = tl.exp(row_minus_max)` and `denominator = tl.sum(numerator, axis=0)`.
    # 7. Store `numerator / denominator` to `output_ptr + row_idx * output_row_stride + col_offsets`.

   
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols
    row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    out_ptrs = output_ptr + row_idx * output_row_stride + col_offsets
    tl.store(out_ptrs, numerator / denominator, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Host wrapper for `fused_softmax_kernel` on 2D tensors."""
    _require_cuda(x, "x")
    assert x.ndim == 2, "Input must be a 2D tensor."
    n_rows, n_cols = x.shape

    # Next power of 2 >= n_cols so the whole row fits in one Triton block
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    output = torch.empty_like(x)

    # TODO 4:
    # Launch `fused_softmax_kernel[(n_rows,)](...)` with appropriate strides and BLOCK_SIZE.
    # Pass `x.stride(0)` and `output.stride(0)` as the row strides.
    # Hint: tune `num_warps` (e.g., 4 or 8) if you want to explore occupancy.

    num_warps = 4 if BLOCK_SIZE <= 1024 else (8 if BLOCK_SIZE <= 4096 else 16)
    fused_softmax_kernel[(n_rows,)](
        x, output, x.stride(0), output.stride(0), n_cols,
        BLOCK_SIZE=BLOCK_SIZE, num_warps=num_warps,
    )
    return output


# =============================================================================
# Exercise 3: Online (Tiled) Softmax
# =============================================================================
#
# Exercise 2 breaks when a row does not fit in one block (think 32k-long rows,
# or attention over a long KV cache). The fix is to walk along the row in
# tiles while keeping two running scalars:
#
#     m = max seen so far            l = sum of exp(x - m) seen so far
#
# When a new tile has max m_tile:
#     m_new = max(m, m_tile)
#     l     = l * exp(m - m_new) + sum(exp(tile - m_new))     # rescale the old sum!
#     m     = m_new
#
# After the loop, a second pass writes exp(x - m) / l.
# This is exactly the update used by FlashAttention and Flash-Decoding, with an
# extra "multiply the running output by exp(m - m_new)" step for the V accumulator.
# Paper: https://arxiv.org/abs/1805.02867

@triton.jit
def online_softmax_kernel(
    input_ptr,
    output_ptr,
    input_row_stride,
    output_row_stride,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """One program per row. BLOCK_SIZE is a TILE size, NOT >= n_cols."""
    # TODO 5:
    # 1. `row = tl.program_id(0)`; build row pointers like in Exercise 2.
    # 2. Initialize scalars: `m = -float("inf")`, `l = 0.0`.
    # 3. PASS 1: `for start in range(0, n_cols, BLOCK_SIZE):`
    #      cols = start + tl.arange(0, BLOCK_SIZE); mask = cols < n_cols
    #      tile = tl.load(row_ptr + cols, mask=mask, other=-float("inf"))
    #      m_new = tl.maximum(m, tl.max(tile, axis=0))
    #      l = l * tl.exp(m - m_new) + tl.sum(tl.exp(tile - m_new), axis=0)
    #      m = m_new
    #    (The first tile always has at least one real column, so m_new is finite
    #    and you never compute -inf - -inf.)
    # 4. PASS 2: loop over tiles again, load, and store `tl.exp(tile - m) / l`.

    
    row = tl.program_id(0)
    in_row_ptr = input_ptr + row * input_row_stride
    out_row_ptr = output_ptr + row * output_row_stride
   
    m = tl.full((), -float("inf"), tl.float32) 
    l = tl.full((), 0.0, tl.float32)  

    # PASS 1: one sweep to find the final max and the normalizer.
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        tile = tl.load(in_row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(tile, axis=0))
        # Rescale the old sum to the new max, then add this tile.
        l = l * tl.exp(m - m_new) + tl.sum(tl.exp(tile - m_new), axis=0)
        m = m_new

    # PASS 2: now m and l are final, so normalize and write.
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        tile = tl.load(in_row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        tl.store(out_row_ptr + cols, tl.exp(tile - m) / l, mask=mask)


def triton_online_softmax(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Host wrapper. Rows can be any length, block_size is fixed and small."""
    _require_cuda(x, "x")
    assert x.ndim == 2, "Input must be a 2D tensor."
    n_rows, n_cols = x.shape
    output = torch.empty_like(x)
    # TODO 6: launch `online_softmax_kernel[(n_rows,)](...)` with BLOCK_SIZE=block_size, then return output.

    # ---- DRAFT ------------------------------------------------------------
    online_softmax_kernel[(n_rows,)](
        x, output, x.stride(0), output.stride(0), n_cols, BLOCK_SIZE=block_size,
    )
    
    return output


# =============================================================================
# Exercise 4: Paged Gather (read through a block table)
# =============================================================================
#
# PagedAttention stores each sequence's KV in fixed-size PAGES scattered
# anywhere in a big pool. A block table maps (sequence, logical block) to a
# physical page. Layout (see INTERFACES.md):
#
#     kv_pool:      (num_blocks, PAGE, kv_heads, head_dim)   contiguous
#     block_table:  (num_seqs, max_blocks_per_seq) int32, contiguous
#     context_lens: (num_seqs,) int32
#
# Token t of sequence s lives at:
#     page = block_table[s, t // PAGE],   slot = t % PAGE
#     address = kv_pool[page, slot]       (a row of kv_heads * head_dim values)
#
# This exercise: copy those rows into a plain contiguous tensor
#     out: (num_seqs, max_ctx, kv_heads, head_dim), zeros where t >= context_len.
# The real attention kernel does the same address math, then does attention
# on the loaded tile instead of storing it.

@triton.jit
def paged_gather_kernel(
    pool_ptr,
    block_table_ptr,
    context_lens_ptr,
    out_ptr,
    max_blocks,        # block_table.shape[1]
    row_elems,         # kv_heads * head_dim
    stride_pool_block,
    stride_pool_slot,
    stride_bt_seq,
    stride_out_seq,
    stride_out_tok,
    PAGE: tl.constexpr,
    BLOCK_E: tl.constexpr,   # next power of two >= row_elems
):
    """Grid: (num_seqs, max_ctx). One program copies one token's K (or V) row."""
    # TODO 7:
    # 1. `seq = tl.program_id(0)`, `t = tl.program_id(1)`.
    # 2. `ctx = tl.load(context_lens_ptr + seq)`.
    #    Padding trick without a Python `if`: `limit = tl.where(t < ctx, row_elems, 0)`.
    #    Valid tokens get limit = row_elems, padding tokens get 0 (so every lane is masked off).
    # 3. `logical_block = tl.minimum(t // PAGE, max_blocks - 1)` (clamped so the
    #    block-table read is always in bounds, even for padding tokens), `slot = t % PAGE`.
    # 4. `phys = tl.load(block_table_ptr + seq * stride_bt_seq + logical_block).to(tl.int64)`
    #    The int64 matters: phys * stride_pool_block overflows int32 once the pool
    #    has more than 2^31 elements (a real bug at 8B scale).
    # 5. `e = tl.arange(0, BLOCK_E)`; `emask = e < limit`
    # 6. `src = pool_ptr + phys * stride_pool_block + slot * stride_pool_slot + e`
    # 7. `vals = tl.load(src, mask=emask, other=0.0)`
    # 8. `tl.store(out_ptr + seq * stride_out_seq + t * stride_out_tok + e, vals, mask=emask)`
    #    (Padding positions are left as the zeros the host wrapper pre-filled.)
    
    pass


def triton_paged_gather(
    pool: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_ctx: int,
) -> torch.Tensor:
    """Host wrapper. Returns (num_seqs, max_ctx, kv_heads, head_dim)."""
    _require_cuda(pool, "pool")
    _require_cuda(block_table, "block_table")
    _require_cuda(context_lens, "context_lens")
    assert pool.is_contiguous() and pool.ndim == 4
    assert block_table.is_contiguous() and block_table.ndim == 2
    assert context_lens.ndim == 1
    num_blocks, page, kv_heads, head_dim = pool.shape
    num_seqs, max_blocks = block_table.shape
    row_elems = kv_heads * head_dim
    out = torch.zeros(num_seqs, max_ctx, kv_heads, head_dim, device=pool.device, dtype=pool.dtype)
    # TODO 8: launch with grid (num_seqs, max_ctx), PAGE=page, BLOCK_E=triton.next_power_of_2(row_elems).
    # `out` is contiguous, so stride_out_seq = max_ctx * row_elems and stride_out_tok = row_elems.
    # Then `return out`.
    raise NotImplementedError("Launch paged_gather_kernel")


def reference_paged_gather(pool, block_table, context_lens, max_ctx):
    """Slow, obviously-correct PyTorch version. Keep this, Week 3 tests reuse it."""
    num_blocks, page, kv_heads, head_dim = pool.shape
    out = torch.zeros(block_table.shape[0], max_ctx, kv_heads, head_dim, device=pool.device, dtype=pool.dtype)
    for s in range(block_table.shape[0]):
        for t in range(int(context_lens[s])):
            out[s, t] = pool[int(block_table[s, t // page]), t % page]
    return out


def make_paged_case(device, page=16, kv_heads=8, head_dim=128, ctx_lens=(1, 16, 17, 33, 5, 100)):
    """Random pool + a block table with SHUFFLED physical pages and ragged lengths."""
    ctx_lens_t = torch.tensor(ctx_lens, dtype=torch.int32, device=device)
    blocks_per_seq = [-(-n // page) for n in ctx_lens]
    max_blocks = max(blocks_per_seq)
    num_blocks = sum(blocks_per_seq) + 7  # spare pages that no sequence owns
    pool = torch.randn(num_blocks, page, kv_heads, head_dim, device=device, dtype=torch.float32)
    perm = torch.randperm(num_blocks, device=device).tolist()
    table = torch.zeros(len(ctx_lens), max_blocks, dtype=torch.int32, device=device)
    i = 0
    for s, nb in enumerate(blocks_per_seq):
        for b in range(nb):
            table[s, b] = perm[i]
            i += 1
    return pool, table, ctx_lens_t, max(ctx_lens)


# =============================================================================
# Verification & Bandwidth Benchmarks
# =============================================================================

def run_correctness(device: torch.device, tiny: bool = False, skip_paged: bool = False) -> None:
    torch.manual_seed(0)

    # --- Exercise 1: Vector Add ---
    size = 300 if tiny else 98_432  # Non-power-of-2 to test boundary masking
    x = torch.randn(size, device=device, dtype=torch.float32)
    y = torch.randn(size, device=device, dtype=torch.float32)
    out_add = triton_add(x, y)
    assert torch.allclose(out_add, x + y), (
        f"Vector add mismatch! Max diff: {(out_add - (x + y)).abs().max().item()}"
    )
    print("[PASS] Exercise 1: Triton Vector Add matches PyTorch.")

    # --- Exercise 2: Fused Softmax (irregular shape tests strides + column masking) ---
    sm_shape = (17, 75) if tiny else (1823, 781)
    s_in = torch.randn(*sm_shape, device=device, dtype=torch.float32)
    out_sm = triton_softmax(s_in)
    assert torch.allclose(out_sm, torch.softmax(s_in, dim=1), atol=1e-5, rtol=1e-4), (
        f"Fused softmax mismatch! Max diff: {(out_sm - torch.softmax(s_in, dim=1)).abs().max().item()}"
    )
    print("[PASS] Exercise 2: Triton Fused Softmax matches PyTorch.")

    # --- Exercise 3: Online Softmax (rows longer than one tile, tiny rows, huge logits) ---
    online_shapes = (
        [(17, 75), (4, 300), (3, 1), (1, 129), (7, 128)]
        if tiny
        else [(1823, 781), (64, 50_000), (3, 1), (1, 129), (7, 128)]
    )
    for shape in online_shapes:
        z = torch.randn(*shape, device=device, dtype=torch.float32) * 5
        ref = torch.softmax(z, dim=1)
        got = triton_online_softmax(z, block_size=128)
        assert torch.allclose(got, ref, atol=1e-5, rtol=1e-4), (
            f"Online softmax mismatch for shape {shape}! Max diff: {(got - ref).abs().max().item()}"
        )
    # Overflow check: exp(100) is inf without max-subtraction.
    big_cols = 200 if tiny else 1000
    big = torch.randn(4, big_cols, device=device, dtype=torch.float32) * 100
    assert torch.allclose(triton_online_softmax(big), torch.softmax(big, dim=1), atol=1e-5, rtol=1e-4), (
        "Online softmax is not numerically stable for large logits!"
    )
    print("[PASS] Exercise 3: Triton Online Softmax matches PyTorch (incl. rows > 1 tile, large logits).")

    # --- Exercise 4: Paged gather (due end of Week 2) ---
    if skip_paged:
        print("[SKIP] Exercise 4 skipped (--skip-paged).")
        return

    paged_cases = (
        [(8, 2, 16, (1, 8, 9, 17))]
        if tiny
        else [
            (16, 8, 128, (1, 16, 17, 33, 5, 100)),
            (16, 2, 32, (1, 16, 17, 33, 5, 100)),
            (32, 8, 128, (1, 16, 17, 33, 5, 100)),
        ]
    )
    try:
        for page, kv_heads, head_dim, ctx_lens in paged_cases:
            pool, table, lens, max_ctx = make_paged_case(device, page, kv_heads, head_dim, ctx_lens)
            ref = reference_paged_gather(pool, table, lens, max_ctx)
            got = triton_paged_gather(pool, table, lens, max_ctx)
            assert torch.equal(got, ref), (
                f"Paged gather mismatch (page={page}, kv_heads={kv_heads}, head_dim={head_dim})! "
                f"Max diff: {(got - ref).abs().max().item()}"
            )
    except NotImplementedError:
        print("[SKIP] Exercise 4 not implemented yet (due end of Week 2); continuing to benchmarks.")
    else:
        print("[PASS] Exercise 4: Triton Paged Gather matches reference (shuffled pages, ragged lengths).")


def run_benchmarks(device: torch.device) -> None:
    print(f"\nRunning Triton benchmarks on {torch.cuda.get_device_name(0)} (Triton {triton.__version__})\n")

    # Vector Add on a large tensor (2^24 float32 elements = 64 MB per tensor)
    big_n = 2**24
    bx = torch.randn(big_n, device=device, dtype=torch.float32)
    by = torch.randn(big_n, device=device, dtype=torch.float32)
    ms_torch_add = triton.testing.do_bench(lambda: bx + by)  # do_bench handles warmup + sync
    ms_triton_add = triton.testing.do_bench(lambda: triton_add(bx, by))
    bytes_add = 3 * bx.numel() * bx.element_size()  # read x, read y, write output
    print(
        f"  Vector Add (N={big_n:,}) | "
        f"PyTorch: {bytes_add * 1e-9 / (ms_torch_add * 1e-3):7.1f} GB/s | "
        f"Triton: {bytes_add * 1e-9 / (ms_triton_add * 1e-3):7.1f} GB/s\n"
    )

    # Softmax across column widths. Compare against your GPU's peak bandwidth
    # (Colab T4 ~300 GB/s, RTX 4060 Laptop ~256 GB/s, L40S ~864 GB/s, A100 SXM ~2039 GB/s).
    M = 4096
    header = (
        f"{'Cols (N)':>10} | {'Naive (GB/s)':>13} | {'Torch (GB/s)':>13} | "
        f"{'Fused (GB/s)':>13} | {'Online (GB/s)':>14}"
    )
    print(header)
    print("-" * len(header))
    for N in [256, 1024, 2048, 4096, 16384]:
        mat = torch.randn(M, N, device=device, dtype=torch.float32)
        bytes_sm = 2 * mat.numel() * mat.element_size()  # 1 read + 1 write ideal

        def gbps(fn):
            return bytes_sm * 1e-9 / (triton.testing.do_bench(fn) * 1e-3)

        print(
            f"{N:>10} | {gbps(lambda: naive_softmax(mat)):>13.1f} | "
            f"{gbps(lambda: torch.softmax(mat, dim=1)):>13.1f} | "
            f"{gbps(lambda: triton_softmax(mat)):>13.1f} | "
            f"{gbps(lambda: triton_online_softmax(mat)):>14.1f}"
        )
    print(
        "\n(Online softmax reads each row twice, so its 'ideal' traffic is 1.5x higher "
        "than the number shown. Do not panic if it looks slower.)"
    )


def verify_and_benchmark() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only-correctness",
        action="store_true",
        help="Run correctness checks only (skip bandwidth benchmarks).",
    )
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Use small test shapes (fast for debugging / TRITON_INTERPRET=1).",
    )
    parser.add_argument(
        "--skip-paged",
        action="store_true",
        help="Skip Exercise 4 (paged gather).",
    )
    args = parser.parse_args()

    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    tiny = args.tiny or interpret
    only_correctness = args.only_correctness or interpret

    if interpret:
        print("[INFO] TRITON_INTERPRET=1 detected: using --tiny shapes and skipping benchmarks.")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif interpret:
        print("[INFO] No CUDA GPU found; running TRITON_INTERPRET=1 on CPU.")
        device = torch.device("cpu")
    else:
        raise RuntimeError(
            "CUDA GPU required to run Triton kernels (use Colab T4, Linux/WSL2 GPU, "
            "or set TRITON_INTERPRET=1 for tiny CPU debugging)."
        )

    run_correctness(device, tiny=tiny, skip_paged=args.skip_paged)
    if not only_correctness:
        run_benchmarks(device)


if __name__ == "__main__":
    verify_and_benchmark()

# INTERFACES.md - Contracts between modules

Everyone codes against this file. If you want to change something here, open a PR that edits this file first and get both tracks (engine and kernels) to approve. Publish the final version by the end of Week 1.

## 1. Notation

| Symbol | Meaning | Qwen3-0.6B | Qwen3-8B |
|---|---|---|---|
| L | decoder layers | 28 | 36 |
| H_q | query heads | 16 | 32 |
| H_kv | KV heads | 8 | 8 |
| D | head_dim (`config.head_dim`) | 128 | 128 |
| P | page size (tokens per KV block) | 16 | 16 |

Verify these against `config.json` before trusting this table.

## 2. KV cache layout

One pool per layer, K and V separate:

```
k_pool[layer], v_pool[layer]: (num_blocks, P, H_kv, D), contiguous, same dtype as the model
```

Token `t` of a sequence lives at `pool[block_table[s, t // P], t % P]`, which is a contiguous row of `H_kv * D` values.

Why this layout: one token's K for all heads is contiguous, so a page is one contiguous `P * H_kv * D` chunk, and the kernel for head `h` reads a strided slice. If the kernel track proves a different layout is clearly faster, change it here and in `reference_paged_gather` together.

## 3. Block table and lengths

```
block_tables:  (num_seqs, max_blocks_per_seq) int32, CUDA
context_lens:  (num_seqs,) int32, CUDA     # number of tokens already in the cache (INCLUDING the token being decoded, see below)
slot_mapping:  (num_new_tokens,) int64, CUDA   # flat slot id = block_id * P + offset, where to write each new K/V
```

- Unused table entries hold `0`. They must never be read: kernels mask by `context_lens`, not by table contents.
- Physical block 0 is a normal block (do not reserve it as a null page unless the BlockManager says so in its docstring).
- Convention for decode: the new token's K/V is written first through `slot_mapping`, then attention runs with `context_lens` that already include it.

## 4. Attention function

Pure-PyTorch reference and Triton kernel share this signature (Week 3 swaps one for the other):

```python
def paged_attention_decode(
    q: Tensor,             # (num_seqs, H_q, D), one query token per sequence
    k_pool: Tensor,        # (num_blocks, P, H_kv, D)
    v_pool: Tensor,        # (num_blocks, P, H_kv, D)
    block_tables: Tensor,  # (num_seqs, max_blocks_per_seq) int32
    context_lens: Tensor,  # (num_seqs,) int32
    scale: float,          # D ** -0.5
) -> Tensor:               # (num_seqs, H_q, D)
```

For a multi-token query block (speculative verification, `q_len = k + 1`), the call takes `q: (num_seqs, q_len, H_q, D)` and applies a causal mask offset by `context_lens - q_len`. Define this variant in Week 2 so Week 5 does not have to retrofit it.

**Prefill** does not use the paged kernel. It uses `torch.nn.functional.scaled_dot_product_attention` (or flash-attn if installed) on the fresh K/V, then writes K/V into the pool through `slot_mapping`. Triton covers decode only.

## 5. Model runner

```python
class ModelRunner:
    def prefill(self, token_ids: list[list[int]], block_tables, slot_mapping) -> Tensor:   # logits (num_seqs, vocab), last position
    def decode(self, last_tokens: Tensor, block_tables, context_lens, slot_mapping) -> Tensor:  # logits (num_seqs, vocab)
```

- The runner owns weights and the KV pools. It never decides which sequence runs, that is the scheduler's job.
- It returns logits, never tokens. Sampling (greedy for tests) lives outside, so speculative decoding can reuse the runner.
- Weights load from `.safetensors` with the HF tensor names (the same names used in `02_kv_cache.py` Part C).

## 6. Block manager

```python
class BlockManager:
    def can_allocate(self, num_tokens: int) -> bool
    def allocate(self, seq_id: int, num_tokens: int) -> None
    def append_slot(self, seq_id: int) -> int           # returns slot id for the next token, allocating a page if needed
    def free(self, seq_id: int) -> None
    def rollback(self, seq_id: int, num_tokens: int) -> None   # Week 5: discard rejected speculative tokens
```

Pool size is computed after a profiling forward pass: `num_blocks = floor((free_gpu_bytes * 0.9) / bytes_per_block)`, where `bytes_per_block = 2 * P * H_kv * D * dtype_bytes * L` (K and V, all layers).

KV bytes per token, for planning: Qwen3-0.6B is about 112 KiB (28 * 8 * 128 * 2 * 2 bytes), Qwen3-8B is about 144 KiB (36 * 8 * 128 * 2 * 2 bytes). An 80 GB H100 holding 16 GB of 8B weights has room for roughly 400k cached tokens.

## 7. Scheduler

- Continuous batching: each step, finished sequences leave and waiting sequences join if `can_allocate` says yes.
- One step is either a prefill step or a decode step (no mixed batches in the MVP).
- Interface to the engine loop: `scheduler.schedule() -> (phase, list[Sequence])` and `scheduler.postprocess(seqs, new_tokens)`.

## 8. Numerical policy

- Exact token-match tests: float32.
- bf16 tests: compare logits with tolerance, report first token divergence, do not assert exact tokens.
- Kernel tests: compare against an fp32 PyTorch reference, tolerance chosen from the dtype (bf16 inputs: `atol=2e-2, rtol=2e-2` on outputs of unit scale is the loosest allowed, tighten if you can). Do not copy `atol=1e-2` blindly, it hides real bugs.
- Mandatory adversarial kernel cases: `context_len = 1`; lengths not divisible by P; lengths exactly equal to a multiple of P; shuffled physical pages; mixed-length batches; `num_seqs = 1`.

## 9. CUDA graph rules (Week 4)

- Capture only fixed shapes. Use batch-size buckets (1, 2, 4, 8, 16, ...) and pad.
- All inputs (`q`, `block_tables`, `context_lens`, `slot_mapping`) live in static preallocated buffers. Copy new values into them before each replay.
- The Triton launch grid must be fixed at capture time. Size it for `max_blocks_per_seq`, and let the kernel read the true length from `context_lens`.
- Compile and warm up every kernel before capture.
- Speculative verification needs its own buckets for `q_len = k + 1`.

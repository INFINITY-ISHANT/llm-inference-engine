# Week 2 MVP

**Definition of done:** The Engine Core & Scheduler pod can serve packed Qwen3-0.6B prompts through a custom model runner with a paged KV pool, allocate/free/rollback blocks without leaks, and continuously admit requests into prefill or decode batches using the shared interfaces. Greedy outputs and logits must match Hugging Face in float32, the runner must work with the pure-PyTorch paged-attention reference, and the test suite must cover block allocation, mixed-length requests, and end-to-end prefill/decode. Triton remains replaceable behind the same attention call signature. The Week 2 model gate is Qwen3-0.6B and Qwen3-8B on an approved GPU node.

## Checks

- `pytest -q` for block manager, scheduler, and kernel reference tests.
- `QWEN3_TEST_MODEL=Qwen/Qwen3-0.6B pytest -q tests/test_model_runner_integration.py` on a GPU with cached weights.
- `QWEN3_TEST_MODEL=Qwen/Qwen3-8B pytest -q tests/test_model_runner_integration.py` on the approved GPU node with cached weights.
- Both integration gates load the model in float32 and compare prefill/decode logits plus greedy generation against Hugging Face.
- Use the Prajna guide for offline model setup and submit GPU-node runs through SLURM.

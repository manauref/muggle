# solver/test

Unit tests for the muggle solver modules. Each test can be built and run via the targets in the root `Makefile`.

| File | Description |
|------|-------------|
| `muggle_test.h` | Lightweight test framework providing assertion macros (`MUGGLE_ASSERT`, `MUGGLE_ASSERT_EQ`, etc.) used by all test files. |
| `test_layout.cu` | Tests for `muggle_layout.h`: validates round-trip conversion between N-dimensional indices and flat linear offsets. Build target: `test_runner`. |
| `test_nccl.cu` | Tests for `muggle_nccl.cu` and `muggle_reduction.cu`: initializes MPI + NCCL across 2 ranks, fills arrays with deterministic values, and verifies that global max and sum reductions return the correct results. Build target: `test_nccl_runner`. |

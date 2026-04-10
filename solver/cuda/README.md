# solver/cuda

CUDA/C++ implementation files for the muggle solver modules. Each file implements the API declared in the corresponding header in `solver/include/`.

| File | Description |
|------|-------------|
| `muggle_memory.cu` | CPU and GPU memory allocation, deallocation, and host↔device copy routines for `muggle_data_t`. |
| `muggle_io.cu` | Key=value input file parser and binary frame output writer. |
| `muggle_nccl.cu` | MPI initialization, local GPU binding via `local_rank`, and NCCL communicator setup and teardown. |
| `muggle_reduction.cu` | Local GPU reductions using `cub::DeviceReduce`, followed by global synchronization via `ncclAllReduce`. |

# solver/include

Public header files defining the core data structures, layouts, and module APIs for the muggle solver.

| File | Description |
|------|-------------|
| `muggle_types.h` | Core type definitions: `muggle_real`, `muggle_grid_info_t`, `muggle_comm_t`, `muggle_data_t`, and `muggle_ndim_idx_t`. |
| `muggle_layout.h` | Functions for converting between N-dimensional indices and flat linear memory offsets (`muggle_get_linear_index`, `muggle_get_ndim_index`). |
| `muggle_memory.h` | API for allocating, freeing, and copying `muggle_data_t` blocks on CPU and GPU. |
| `muggle_io.h` | API for reading solver input configuration files and writing binary output frames. |
| `muggle_nccl.h` | API for initializing and finalizing the MPI + NCCL parallel communication context (`muggle_comm_t`). |
| `muggle_reduction.h` | API for computing global max and sum reductions across all GPUs using CUB and NCCL. |

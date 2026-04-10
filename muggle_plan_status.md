# Muggle: GPU-Accelerated Gyrofluid Multiscale Solver - Project Status

## Objective
To build a high-performance, GPU-accelerated pseudo-spectral gyrofluid multiscale solver named "muggle". The solver handles plasma turbulence in multi-dimensional space (scaled dynamically using `MUGGLE_MAX_DIM`) for arbitrary numbers of species with periodic boundary conditions, supporting both gyrofluid and adiabatic species. 

It solves a gyrofluid model for density and perpendicular temperature with 2/3 dealiasing in the ExB nonlinearity. The electrostatic potential will be derived from a quasineutrality equation. The solver targets distributed GPU architectures using NCCL for domain decomposition, cuFFTMp for distributed fast Fourier transforms, and cub for parallel reductions.

---

## 🟢 Completed Milestones (Local Implementation)

We have successfully constructed the structural foundation and tested it using a lightweight local `make test` environment wrapper running natively in C++.

### 1. Types & Data Organization
- **`muggle_types.h`**: Configured with `#define MUGGLE_MAX_DIM 3`. Constructed with dynamic bounding box mappings like `int nx[MUGGLE_MAX_DIM]` and `int nx_tot[MUGGLE_MAX_DIM]`. The central structure has been tightly unified to `muggle_data_t`.
- **`muggle_layout.h`**: Replaced rigid dimension scaling with algorithmic iteration (`for (int d = 0; d < MUGGLE_MAX_DIM; ++d)`) mapped down natively into a N-Dimensional struct index block wrapper `muggle_ndim_idx_t`. Tested cleanly inside `test_layout.cu`.

### 2. Memory APIs (`muggle_memory.h` / `.cu`)
- Built routines to handle unified CPU/GPU allocation mapping over abstract layouts and generic dimension volumes (`muggle_memory_alloc`, `muggle_memory_free`, `muggle_memory_copy`).

### 3. File I/O (`muggle_io.h` / `.cu`)
- Key=value pair Config readers robustly map configurations onto array-bound N-dimensional space natively (i.e. `n0`, `n1`, `n2` alias checking vs `nx`, `ny`, `nz`).
- Serialized binary format dumps frame state explicitly bounded by metadata headers.

### 4. Parallel Dependencies (`muggle_nccl` & `muggle_reduction`)
- Handled multi-GPU domain decomposition natively.
- Executed local array reductions using `CUB` synced uniformly over cluster space via `ncclAllReduce`.

---

## 🟡 Remaining Milestones (To Be Executed on the Cluster)

### 2. PDE Logic (`muggle_fft`, `muggle_quasineutrality`, `muggle_rhs`)
- Implementation of multidimensional Fourier Transforms directly scaling `cuFFTMp` across distributed multi-nodes mapping up over the unified `muggle_data_t` memory layout.
- Solver wrappers parsing quasineutrality matrices and enforcing explicit 2/3 dealiasing filters on ExB outputs.

### 3. Orchestration & Time Step (`muggle_time.cu` & `muggle.cu`)
- Execute native integrations parsing through dynamically constrained SSP-RK3 execution logic relying cleanly on dynamic memory bounds, routing back effectively via `Makefile` targeting MPI & cuFFTMp paths on node.

#ifndef MUGGLE_TYPES_H
#define MUGGLE_TYPES_H

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifndef MUGGLE_MAX_DIM
#define MUGGLE_MAX_DIM 3
#endif

// Floating point precision selector
// By default, double precision. Can be overridden in makefile.
#ifndef MUGGLE_PRECISION_SINGLE
typedef double muggle_real;
#else
typedef float muggle_real;
#endif

// A multi-dimensional index structure for readability when necessary
typedef struct {
    int s; // Species
    int m; // Moment
    int x[MUGGLE_MAX_DIM]; // Spatial indices
} muggle_ndim_idx_t;

// Structure to hold runtime dimensions for the solver
typedef struct {
    int num_species;
    int num_moments;
    
    int nx[MUGGLE_MAX_DIM];
    
    // Ghost cell sizes (if any)
    int ghost[MUGGLE_MAX_DIM];
    
    // Total sizes including ghost cells
    int nx_tot[MUGGLE_MAX_DIM];
} muggle_grid_info_t;

#ifdef __cplusplus
#include <nccl.h>
#include <cuda_runtime.h>
#else
typedef void* ncclComm_t;
typedef void* cudaStream_t;
#endif

// Parallel communication context
typedef struct {
    int rank;
    int size;
    int local_rank;
    ncclComm_t comm;
    cudaStream_t stream;
} muggle_comm_t;

// A descriptor for a flat memory block containing simulation data
typedef struct {
    void* data;          // Flat generic array
    size_t data_size;    // Size of allocation
    bool on_gpu;         // true if data resides on the GPU
    bool real_data;      // true if data is real (muggle_real), false if complex (muggle_real[2])
    muggle_grid_info_t grid;
    muggle_comm_t comm_ctx; // Attached communication context
} muggle_data_t;

#endif // MUGGLE_TYPES_H

#include "muggle_memory.h"
#include <stdio.h>
#include <stdlib.h>

#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

extern "C" muggle_error_t muggle_memory_alloc(muggle_data_t* mem, const muggle_grid_info_t* grid, int on_gpu) {
    if (!mem || !grid) return MUGGLE_ERR_MEM;
    
    mem->grid = *grid;
    mem->on_gpu = on_gpu;
    
    size_t total_elements = (size_t)grid->num_species * grid->num_moments;
    for (int d = 0; d < MUGGLE_MAX_DIM; ++d) {
        total_elements *= grid->nx_tot[d];
    }
                            
    mem->data_size = total_elements * sizeof(muggle_real);
    
    if (on_gpu) {
#ifdef __CUDACC__
        cudaError_t err = cudaMalloc(&mem->data, mem->data_size);
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA malloc failed: %s\n", cudaGetErrorString(err));
            return MUGGLE_ERR_CUDA;
        }
        cudaMemset(mem->data, 0, mem->data_size);
#else
        fprintf(stderr, "Requested GPU memory but built without CUDA support.\n");
        return MUGGLE_ERR_CUDA;
#endif
    } else {
        mem->data = calloc(total_elements, sizeof(muggle_real));
        if (!mem->data) return MUGGLE_ERR_MEM;
    }
    
    return MUGGLE_SUCCESS;
}

extern "C" muggle_error_t muggle_memory_free(muggle_data_t* mem) {
    if (!mem || !mem->data) return MUGGLE_SUCCESS;
    
    if (mem->on_gpu) {
#ifdef __CUDACC__
        cudaFree(mem->data);
#endif
    } else {
        free(mem->data);
    }
    mem->data = NULL;
    mem->data_size = 0;
    return MUGGLE_SUCCESS;
}

extern "C" muggle_error_t muggle_memory_copy(muggle_data_t* dest, const muggle_data_t* src) {
    if (!dest || !src || dest->data_size != src->data_size) return MUGGLE_ERR_MEM;
    
#ifdef __CUDACC__
    cudaMemcpyKind kind = cudaMemcpyHostToHost;
    if (dest->on_gpu && !src->on_gpu) kind = cudaMemcpyHostToDevice;
    else if (!dest->on_gpu && src->on_gpu) kind = cudaMemcpyDeviceToHost;
    else if (dest->on_gpu && src->on_gpu) kind = cudaMemcpyDeviceToDevice;
    
    if (kind != cudaMemcpyHostToHost) {
        cudaError_t err = cudaMemcpy(dest->data, src->data, dest->data_size, kind);
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA memcpy failed: %s\n", cudaGetErrorString(err));
            return MUGGLE_ERR_CUDA;
        }
    } else {
        // C fallback
        for(size_t i = 0; i < dest->data_size; ++i) {
            ((char*)dest->data)[i] = ((char*)src->data)[i];
        }
    }
#else
    if (dest->on_gpu || src->on_gpu) {
        fprintf(stderr, "CUDA required for GPU copies\n");
        return MUGGLE_ERR_CUDA;
    }
    for(size_t i = 0; i < dest->data_size; ++i) {
        ((char*)dest->data)[i] = ((char*)src->data)[i];
    }
#endif

    return MUGGLE_SUCCESS;
}

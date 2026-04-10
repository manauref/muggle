#ifndef MUGGLE_LAYOUT_H
#define MUGGLE_LAYOUT_H

#include "muggle_types.h"

#ifdef __CUDACC__
#define MUGGLE_HOST_DEVICE __host__ __device__
#else
#define MUGGLE_HOST_DEVICE
#endif

/**
 * Computes the 1D linear generic index from an ND index.
 * Note: Data order in memory is [Species][Moment][Dim0][Dim1]... 
 */
MUGGLE_HOST_DEVICE inline size_t muggle_get_linear_index(
    const muggle_ndim_idx_t* idx,
    const muggle_grid_info_t* grid) 
{
    size_t linear_index = idx->s;
    linear_index = linear_index * grid->num_moments + idx->m;
    
    for (int d = 0; d < MUGGLE_MAX_DIM; ++d) {
        linear_index = linear_index * grid->nx_tot[d] + idx->x[d];
    }
    
    return linear_index;
}

/**
 * Computes the ND index from a 1D linear generic index.
 */
MUGGLE_HOST_DEVICE inline muggle_ndim_idx_t muggle_get_ndim_index(
    size_t linear_index, 
    const muggle_grid_info_t* grid) 
{
    muggle_ndim_idx_t idx;
    
    for (int d = MUGGLE_MAX_DIM - 1; d >= 0; --d) {
        idx.x[d] = linear_index % grid->nx_tot[d];
        linear_index /= grid->nx_tot[d];
    }
    
    idx.m = linear_index % grid->num_moments;
    idx.s = linear_index / grid->num_moments;
    
    return idx;
}

#endif // MUGGLE_LAYOUT_H

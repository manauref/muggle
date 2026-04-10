#ifndef MUGGLE_MEMORY_H
#define MUGGLE_MEMORY_H

#include "muggle_types.h"

// Define error codes
typedef enum {
    MUGGLE_SUCCESS = 0,
    MUGGLE_ERR_CUDA = 1,
    MUGGLE_ERR_MEM = 2
} muggle_error_t;

#ifdef __cplusplus
extern "C" {
#endif

// Allocate and initialize memory
muggle_error_t muggle_memory_alloc(muggle_data_t* mem, const muggle_grid_info_t* grid, int on_gpu);

// Free memory safely
muggle_error_t muggle_memory_free(muggle_data_t* mem);

// Copy memory (Host to Device, Device to Host, or Device to Device)
muggle_error_t muggle_memory_copy(muggle_data_t* dest, const muggle_data_t* src);

#ifdef __cplusplus
}
#endif

#endif // MUGGLE_MEMORY_H

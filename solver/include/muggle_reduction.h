#ifndef MUGGLE_REDUCTION_H
#define MUGGLE_REDUCTION_H

#include "muggle_types.h"
#include "muggle_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

// Local CUB reduction over the generic flat array, followed by ncclAllReduce to globally synchronize.
// The result is populated on all ranks directly on the GPU if out_d is provided, or host if out_h is provided.

muggle_error_t muggle_reduce_max_real(const muggle_data_t* data, muggle_real* out_h, muggle_real* out_d);

muggle_error_t muggle_reduce_sum_real(const muggle_data_t* data, muggle_real* out_h, muggle_real* out_d);

#ifdef __cplusplus
}
#endif

#endif // MUGGLE_REDUCTION_H

#include "muggle_reduction.h"
#include <cub/cub.cuh>
#include <nccl.h>

#define NCCLCHECK_R(cmd) do {                       \
  ncclResult_t res = cmd;                           \
  if (res != ncclSuccess) {                         \
    printf("NCCL failure %s:%d '%s'\n",             \
           __FILE__,__LINE__,ncclGetErrorString(res)); \
    return MUGGLE_ERR_CUDA;                         \
  }                                                 \
} while(0)

#define CUDACHECK_R(cmd) do {                       \
  cudaError_t res = cmd;                            \
  if (res != cudaSuccess) {                         \
    printf("CUDA failure %s:%d '%s'\n",             \
           __FILE__,__LINE__,cudaGetErrorString(res)); \
    return MUGGLE_ERR_CUDA;                         \
  }                                                 \
} while(0)

muggle_error_t muggle_reduce_max_real(const muggle_data_t* data, muggle_real* out_h, muggle_real* out_d) {
    if (!data->on_gpu) return MUGGLE_ERR_MEM;
    
    size_t num_elements = data->data_size / sizeof(muggle_real);
    const muggle_real* d_in = (const muggle_real*)data->data;
    
    muggle_real* d_local_out;
    CUDACHECK_R(cudaMalloc(&d_local_out, sizeof(muggle_real)));
    
    void* d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    
    CUDACHECK_R(cub::DeviceReduce::Max(d_temp_storage, temp_storage_bytes, d_in, d_local_out, num_elements, data->comm_ctx.stream));
    CUDACHECK_R(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    CUDACHECK_R(cub::DeviceReduce::Max(d_temp_storage, temp_storage_bytes, d_in, d_local_out, num_elements, data->comm_ctx.stream));
    
    ncclDataType_t nccl_type = (sizeof(muggle_real) == 8) ? ncclDouble : ncclFloat;
    
    muggle_real* d_global_out;
    if (out_d) {
        d_global_out = out_d;
    } else {
        CUDACHECK_R(cudaMalloc(&d_global_out, sizeof(muggle_real)));
    }

    if (data->comm_ctx.comm) {
        NCCLCHECK_R(ncclAllReduce((const void*)d_local_out, (void*)d_global_out, 1, nccl_type, ncclMax, data->comm_ctx.comm, data->comm_ctx.stream));
    } else {
        CUDACHECK_R(cudaMemcpyAsync(d_global_out, d_local_out, sizeof(muggle_real), cudaMemcpyDeviceToDevice, data->comm_ctx.stream));
    }
    
    if (out_h) {
        CUDACHECK_R(cudaMemcpyAsync(out_h, d_global_out, sizeof(muggle_real), cudaMemcpyDeviceToHost, data->comm_ctx.stream));
    }
    
    CUDACHECK_R(cudaStreamSynchronize(data->comm_ctx.stream));
    
    CUDACHECK_R(cudaFree(d_temp_storage));
    CUDACHECK_R(cudaFree(d_local_out));
    if (!out_d) {
        CUDACHECK_R(cudaFree(d_global_out));
    }
    
    return MUGGLE_SUCCESS;
}

muggle_error_t muggle_reduce_sum_real(const muggle_data_t* data, muggle_real* out_h, muggle_real* out_d) {
    if (!data->on_gpu) return MUGGLE_ERR_MEM;
    
    size_t num_elements = data->data_size / sizeof(muggle_real);
    const muggle_real* d_in = (const muggle_real*)data->data;
    
    muggle_real* d_local_out;
    CUDACHECK_R(cudaMalloc(&d_local_out, sizeof(muggle_real)));
    
    void* d_temp_storage = NULL;
    size_t temp_storage_bytes = 0;
    
    CUDACHECK_R(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_local_out, num_elements, data->comm_ctx.stream));
    CUDACHECK_R(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    CUDACHECK_R(cub::DeviceReduce::Sum(d_temp_storage, temp_storage_bytes, d_in, d_local_out, num_elements, data->comm_ctx.stream));
    
    ncclDataType_t nccl_type = (sizeof(muggle_real) == 8) ? ncclDouble : ncclFloat;
    
    muggle_real* d_global_out;
    if (out_d) {
        d_global_out = out_d;
    } else {
        CUDACHECK_R(cudaMalloc(&d_global_out, sizeof(muggle_real)));
    }

    if (data->comm_ctx.comm) {
        NCCLCHECK_R(ncclAllReduce((const void*)d_local_out, (void*)d_global_out, 1, nccl_type, ncclSum, data->comm_ctx.comm, data->comm_ctx.stream));
    } else {
        CUDACHECK_R(cudaMemcpyAsync(d_global_out, d_local_out, sizeof(muggle_real), cudaMemcpyDeviceToDevice, data->comm_ctx.stream));
    }
    
    if (out_h) {
        CUDACHECK_R(cudaMemcpyAsync(out_h, d_global_out, sizeof(muggle_real), cudaMemcpyDeviceToHost, data->comm_ctx.stream));
    }
    
    CUDACHECK_R(cudaStreamSynchronize(data->comm_ctx.stream));
    
    CUDACHECK_R(cudaFree(d_temp_storage));
    CUDACHECK_R(cudaFree(d_local_out));
    if (!out_d) {
        CUDACHECK_R(cudaFree(d_global_out));
    }
    
    return MUGGLE_SUCCESS;
}

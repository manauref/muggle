#include "muggle_nccl.h"
#include "muggle_reduction.h"
#include "muggle_types.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char** argv) {
    muggle_comm_t comm;
    // Comm init
    if (muggle_comm_init(&comm, argc, argv) != MUGGLE_SUCCESS) {
        return EXIT_FAILURE;
    }
    
    // We want to test reduction. 
    // Create local array
    muggle_data_t data;
    data.on_gpu = 1;
    size_t num_elements = 1000;
    data.data_size = num_elements * sizeof(muggle_real);
    data.comm_ctx = comm;
    
    muggle_real* d_data;
    cudaMalloc(&d_data, data.data_size);
    data.data = d_data;
    
    // Fill array with something deterministic.
    muggle_real* h_data = (muggle_real*)malloc(data.data_size);
    muggle_real local_sum_expected = 0;
    muggle_real local_max_expected = 0;
    for (size_t i = 0; i < num_elements; ++i) {
        h_data[i] = (muggle_real)(comm.rank * num_elements + i + 1);
        local_sum_expected += h_data[i];
        if (h_data[i] > local_max_expected) {
            local_max_expected = h_data[i];
        }
    }
    
    cudaMemcpyAsync(d_data, h_data, data.data_size, cudaMemcpyHostToDevice, comm.stream);
    cudaStreamSynchronize(comm.stream);
    
    muggle_real out_max_h = 0;
    muggle_error_t err_max = muggle_reduce_max_real(&data, &out_max_h, NULL);
    if (err_max != MUGGLE_SUCCESS) {
        printf("Error running max reduction\n");
    }
    
    muggle_real out_sum_h = 0;
    muggle_error_t err_sum = muggle_reduce_sum_real(&data, &out_sum_h, NULL);
    if (err_sum != MUGGLE_SUCCESS) {
        printf("Error running sum reduction\n");
    }
    
    // Wait for everything
    cudaStreamSynchronize(comm.stream);
    
    // Compute total expected sum and max across all ranks
    muggle_real global_sum_expected = 0;
    muggle_real global_max_expected = 0;
    for (int r = 0; r < comm.size; ++r) {
        muggle_real r_sum = 0;
        muggle_real r_max = 0;
        for (size_t i = 0; i < num_elements; ++i) {
            muggle_real val = (muggle_real)(r * num_elements + i + 1);
            r_sum += val;
            if (val > r_max) r_max = val;
        }
        global_sum_expected += r_sum;
        if (r_max > global_max_expected) global_max_expected = r_max;
    }
    
    int success = 1;
    if (out_max_h != global_max_expected) {
        printf("Rank %d max failed! Expected %f, got %f\n", comm.rank, global_max_expected, out_max_h);
        success = 0;
    }
    if (out_sum_h != global_sum_expected) {
        printf("Rank %d sum failed! Expected %f, got %f\n", comm.rank, global_sum_expected, out_sum_h);
        success = 0;
    }
    
    if (success && comm.rank == 0) {
        printf("All NCCL/CUB reduction tests passed! Expected SUM: %f, Expected MAX: %f\n", global_sum_expected, global_max_expected);
    }
    
    cudaFree(d_data);
    free(h_data);
    
    muggle_comm_finalize(&comm);
    
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}

#include "muggle_nccl.h"
#include <mpi.h>
#include <nccl.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

#define NCCLCHECK(cmd) do {                         \
  ncclResult_t res = cmd;                           \
  if (res != ncclSuccess) {                         \
    printf("NCCL failure %s:%d '%s'\n",             \
           __FILE__,__LINE__,ncclGetErrorString(res)); \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

#define CUDACHECK(cmd) do {                         \
  cudaError_t res = cmd;                            \
  if (res != cudaSuccess) {                         \
    printf("CUDA failure %s:%d '%s'\n",             \
           __FILE__,__LINE__,cudaGetErrorString(res)); \
    exit(EXIT_FAILURE);                             \
  }                                                 \
} while(0)

// Helper to get local rank 
static int get_local_rank(int rank, int size) {
    MPI_Comm shared_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &shared_comm);
    int local_rank;
    MPI_Comm_rank(shared_comm, &local_rank);
    MPI_Comm_free(&shared_comm);
    return local_rank;
}

muggle_error_t muggle_comm_init(muggle_comm_t* comm, int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
    
    MPI_Comm_rank(MPI_COMM_WORLD, &comm->rank);
    MPI_Comm_size(MPI_COMM_WORLD, &comm->size);
    
    comm->local_rank = get_local_rank(comm->rank, comm->size);
    
    int num_devices = 0;
    CUDACHECK(cudaGetDeviceCount(&num_devices));
    int target_device = comm->local_rank % num_devices;
    CUDACHECK(cudaSetDevice(target_device));
    
    ncclUniqueId id;
    if (comm->rank == 0) {
        NCCLCHECK(ncclGetUniqueId(&id));
    }
    MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);
    
    NCCLCHECK(ncclCommInitRank(&comm->comm, comm->size, id, comm->rank));
    CUDACHECK(cudaStreamCreate(&comm->stream));
    
    return MUGGLE_SUCCESS;
}

muggle_error_t muggle_comm_finalize(muggle_comm_t* comm) {
    if (comm->stream) {
        CUDACHECK(cudaStreamSynchronize(comm->stream));
        CUDACHECK(cudaStreamDestroy(comm->stream));
    }
    if (comm->comm) {
        NCCLCHECK(ncclCommDestroy(comm->comm));
    }
    MPI_Finalize();
    return MUGGLE_SUCCESS;
}

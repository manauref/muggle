#ifndef MUGGLE_NCCL_H
#define MUGGLE_NCCL_H

#include "muggle_types.h"
#include "muggle_memory.h"

#ifdef __cplusplus
extern "C" {
#endif

// Initialize MPI, discover local rank, bind to target GPU, and setup NCCL comm
muggle_error_t muggle_comm_init(muggle_comm_t* comm, int argc, char** argv);

// Synchronize and destroy the communication context and streams
muggle_error_t muggle_comm_finalize(muggle_comm_t* comm);

#ifdef __cplusplus
}
#endif

#endif // MUGGLE_NCCL_H

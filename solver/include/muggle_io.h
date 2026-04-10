#ifndef MUGGLE_IO_H
#define MUGGLE_IO_H

#include "muggle_types.h"

// System run configuration
typedef struct {
    int nx[MUGGLE_MAX_DIM];
    int num_species;
    int num_frames;
    double dt;
    double t_end;
    char output_dir[256];
} muggle_config_t;

#ifdef __cplusplus
extern "C" {
#endif

// Parse input settings from raw text file (key=value)
int muggle_io_parse_config(const char* filepath, muggle_config_t* config);

// Write simulation frame to unformatted binary output
int muggle_io_write_state(const char* prefix, int frame, const muggle_data_t* mem);

#ifdef __cplusplus
}
#endif

#endif // MUGGLE_IO_H

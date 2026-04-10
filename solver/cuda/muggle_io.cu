#include "muggle_io.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" int muggle_io_parse_config(const char* filepath, muggle_config_t* config) {
    if (!config) return -1;
    
    // Set defaults
    for (int d = 0; d < MUGGLE_MAX_DIM; ++d) {
        config->nx[d] = 32;
    }
    config->num_species = 2;
    config->num_frames = 10;
    config->dt = 0.001;
    config->t_end = 1.0;
    strcpy(config->output_dir, ".");
    
    FILE* fp = fopen(filepath, "r");
    if (!fp) {
        fprintf(stderr, "Failed to open config file: %s\n", filepath);
        return -1;
    }
    
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        char key[128], val[128];
        if (sscanf(line, "%127[^= ] = %127s", key, val) == 2 || 
            sscanf(line, "%127[^=]=%127s", key, val) == 2) {
            
            // Map nx, ny, nz to indices (dimension 0,1,2 respectively for legacy keys, or n0, n1, n2)
            if (strcmp(key, "n0") == 0 || strcmp(key, "nx") == 0) config->nx[0] = atoi(val);
            else if (strcmp(key, "n1") == 0 || strcmp(key, "ny") == 0) config->nx[1] = atoi(val);
            else if (strcmp(key, "n2") == 0 || strcmp(key, "nz") == 0) config->nx[2] = atoi(val);
            else if (strcmp(key, "num_species") == 0) config->num_species = atoi(val);
            else if (strcmp(key, "num_frames") == 0) config->num_frames = atoi(val);
            else if (strcmp(key, "dt") == 0) config->dt = atof(val);
            else if (strcmp(key, "t_end") == 0) config->t_end = atof(val);
            else if (strcmp(key, "output_dir") == 0) strncpy(config->output_dir, val, 255);
        }
    }
    
    fclose(fp);
    return 0;
}

extern "C" int muggle_io_write_state(const char* prefix, int frame, const muggle_data_t* mem) {
    if (!mem || !mem->data) return -1;
    
    char filename[512];
    snprintf(filename, sizeof(filename), "%s_%04d.bin", prefix, frame);
    
    FILE* fp = fopen(filename, "wb");
    if (!fp) {
        fprintf(stderr, "Failed to open output file: %s\n", filename);
        return -1;
    }
    
    // Write header metadata implicitly
    fwrite(&mem->grid, sizeof(muggle_grid_info_t), 1, fp);
    
    if (mem->on_gpu) {
        fprintf(stderr, "Error: I/O write expects host memory buffer.\n");
        fclose(fp);
        return -1;
    }
    
    size_t written = fwrite(mem->data, 1, mem->data_size, fp);
    fclose(fp);
    
    return written == mem->data_size ? 0 : -1;
}

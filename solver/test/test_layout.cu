#include "muggle_test.h"
#include "muggle_layout.h"

MUGGLE_TEST(layout_roundtrip) {
    muggle_grid_info_t grid;
    grid.num_species = 2;
    grid.num_moments = 3;
    grid.nx_tot[0] = 4;
    grid.nx_tot[1] = 10;
    grid.nx_tot[2] = 10;
    
    // Pick a random N-d coordinate
    muggle_ndim_idx_t in_idx;
    in_idx.s = 1;
    in_idx.m = 2;
    in_idx.x[0] = 3;
    in_idx.x[1] = 6;
    in_idx.x[2] = 8;
    
    size_t linear = muggle_get_linear_index(&in_idx, &grid);
    muggle_ndim_idx_t idx = muggle_get_ndim_index(linear, &grid);
    
    MUGGLE_EXPECT_EQ(in_idx.s, idx.s);
    MUGGLE_EXPECT_EQ(in_idx.m, idx.m);
    for (int d = 0; d < MUGGLE_MAX_DIM; ++d) {
        MUGGLE_EXPECT_EQ(in_idx.x[d], idx.x[d]);
    }
    
    // Check bounds
    muggle_ndim_idx_t max_idx;
    max_idx.s = 1; max_idx.m = 2;
    max_idx.x[0] = 3; max_idx.x[1] = 9; max_idx.x[2] = 9;
    
    size_t max_index = muggle_get_linear_index(&max_idx, &grid);
    size_t expected_total_size = 2 * 3 * 4 * 10 * 10;
    MUGGLE_EXPECT_EQ(max_index, expected_total_size - 1);
}

int main(int argc, char** argv) {
    run_test_layout_roundtrip();
    MUGGLE_TEST_SUMMARY();
    return 0;
}

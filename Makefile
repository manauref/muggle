CXX := mpicxx
NVCC_PATH := $(shell which nvcc 2>/dev/null)
ifeq ($(NVCC_PATH),)
    # No nvcc found
    NVCC_CMD := $(CXX) -x c++
    LINK_CMD := $(CXX)
else
    NVCC_CMD := $(NVCC_PATH) -ccbin=mpicxx
    LINK_CMD := $(NVCC_PATH) -ccbin=mpicxx
endif

INCLUDES := -I./solver/include -I./solver/test -I/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/math_libs/12.9/targets/x86_64-linux/include
CFLAGS := -O3 -std=c++14 $(INCLUDES)
LDFLAGS := -L/opt/nvidia/hpc_sdk/Linux_x86_64/25.5/math_libs/12.9/targets/x86_64-linux/lib -lnccl -lcufftMp -lcufft

BIN_DIR := solver/bin
OBJ_DIR := solver/obj

# Tests
TEST_BIN := $(BIN_DIR)/test_runner
TEST_NCCL := $(BIN_DIR)/test_nccl_runner

.PHONY: all test clean test_nccl

all: $(TEST_BIN) $(TEST_NCCL)

$(OBJ_DIR)/test_layout.o: solver/test/test_layout.cu
	@mkdir -p $(OBJ_DIR)
	$(NVCC_CMD) $(CFLAGS) -c $< -o $@

$(TEST_BIN): $(OBJ_DIR)/test_layout.o
	@mkdir -p $(BIN_DIR)
	$(LINK_CMD) $(CFLAGS) $^ -o $@ $(LDFLAGS)

$(OBJ_DIR)/muggle_nccl.o: solver/cuda/muggle_nccl.cu
	@mkdir -p $(OBJ_DIR)
	$(NVCC_CMD) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/muggle_reduction.o: solver/cuda/muggle_reduction.cu
	@mkdir -p $(OBJ_DIR)
	$(NVCC_CMD) $(CFLAGS) -c $< -o $@

$(OBJ_DIR)/test_nccl.o: solver/test/test_nccl.cu
	@mkdir -p $(OBJ_DIR)
	$(NVCC_CMD) $(CFLAGS) -c $< -o $@

$(TEST_NCCL): $(OBJ_DIR)/test_nccl.o $(OBJ_DIR)/muggle_nccl.o $(OBJ_DIR)/muggle_reduction.o
	@mkdir -p $(BIN_DIR)
	$(LINK_CMD) $(CFLAGS) $^ -o $@ $(LDFLAGS)

test: $(TEST_BIN) test_nccl
	$(TEST_BIN)

test_nccl: $(TEST_NCCL)
	mpirun -np 2 $(TEST_NCCL)

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR) *.o

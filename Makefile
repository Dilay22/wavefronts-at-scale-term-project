CXX = g++
MPICXX = mpicxx
NVCC = nvcc
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra
CUDAFLAGS = -std=c++17 -O2 -lineinfo -arch=sm_75
CPU = sw_sequential sw_omp_diagonal sw_omp_tiled sw_skew_sequential sw_skew_omp sw_skew_omp_tiled
all: cpu mpi cuda
cpu: $(addprefix build/,$(CPU))
mpi: build/sw_mpi build/mpi_pingpong
cuda: build/sw_cuda build/sw_skew_cuda
build:
	mkdir -p build
build/sw_%: src/sw_%.cpp src/main.cpp src/alignment.h | build
	$(CXX) $(CXXFLAGS) -fopenmp src/main.cpp $< -o $@
build/sw_mpi: src/sw_mpi.cpp | build
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX=1 $< -o $@
build/mpi_pingpong: src/mpi_pingpong.cpp | build
	$(MPICXX) $(CXXFLAGS) -DOMPI_SKIP_MPICXX=1 $< -o $@
build/sw_cuda: src/main.cpp src/sw_cuda.cu src/alignment.h | build
	$(NVCC) $(CUDAFLAGS) src/main.cpp src/sw_cuda.cu -o $@
build/sw_skew_cuda: src/main.cpp src/sw_skew_cuda.cu src/alignment.h | build
	$(NVCC) $(CUDAFLAGS) src/main.cpp src/sw_skew_cuda.cu -o $@
check: cpu
	python3 scripts/check_sequential.py build/sw_sequential
	OMP_NUM_THREADS=1 python3 scripts/check_sequential.py build/sw_omp_diagonal
	OMP_NUM_THREADS=2 python3 scripts/check_sequential.py build/sw_omp_diagonal
	OMP_NUM_THREADS=1 SW_TILE_SIZE=64 python3 scripts/check_sequential.py build/sw_omp_tiled
	OMP_NUM_THREADS=2 SW_TILE_SIZE=64 python3 scripts/check_sequential.py build/sw_omp_tiled
openmp-experiments: cpu
	python3 scripts/benchmark_openmp.py
mpi-experiments: cpu mpi
	python3 scripts/run_mpi_stage.py
	python3 scripts/refine_mpi_model.py
cuda-experiments: cpu cuda
	python3 scripts/run_cuda_stage.py
	python3 scripts/profile_cuda_large.py
extension-experiments: cpu cuda
	python3 scripts/run_extension_stage.py
final-experiments: cpu mpi
	python3 scripts/final_benchmarks.py
	python3 scripts/finish_final.py
verify-logs:
	python3 scripts/verify_submission.py
.PHONY: all cpu mpi cuda check openmp-experiments mpi-experiments cuda-experiments extension-experiments final-experiments verify-logs

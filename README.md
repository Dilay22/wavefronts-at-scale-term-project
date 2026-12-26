# Wavefronts at Scale

Dilay Selim, Student ID 1006675, ACP term project

This is my parallel local sequence alignment (Smith-Waterman) project: a sequential baseline, two OpenMP versions, an MPI pipeline, three CUDA kernels and extension D3 (skewed dependency).

My personal ID is 5: seed 5017, match +3, mismatch -3, gap -6.

## Build

I have a MacBook, which has no NVIDIA GPU, so I used Google Colab: Tesla T4, one Xeon core with two hardware threads, GCC, Open MPI and nvcc.

```sh
make cpu mpi   # without a GPU
make all       # everything, including CUDA
```

For a different GPU, change `-arch` in `CUDAFLAGS`. For the Python scripts, run `pip install -r requirements.txt`.

## Run

Arguments are `N M ID`. MPI takes the block height as a fourth argument.

```sh
build/sw_sequential 100000 100000 5
OMP_NUM_THREADS=2 build/sw_omp_diagonal 100000 100000 5
OMP_NUM_THREADS=2 SW_TILE_SIZE=128 build/sw_omp_tiled 100000 100000 5
mpiexec --use-hwthread-cpus --bind-to none -n 2 build/sw_mpi 100000 100000 5 256
SW_CUDA_MODE=naive build/sw_cuda 100000 100000 5
SW_CUDA_MODE=tiled SW_TILE_SIZE=128 build/sw_cuda 100000 100000 5
SW_CUDA_MODE=optimized SW_TILE_SIZE=128 build/sw_cuda 100000 100000 5
```

On Colab, which runs as root, add `--allow-run-as-root` to `mpiexec`.

D3 versions:

```sh
build/sw_skew_sequential 10000 10000 5
OMP_NUM_THREADS=2 build/sw_skew_omp 10000 10000 5
OMP_NUM_THREADS=2 SW_TILE_SIZE=128 build/sw_skew_omp_tiled 10000 10000 5
SW_CUDA_MODE=tiled SW_TILE_SIZE=256 build/sw_skew_cuda 100000 100000 5
```

Each program prints `best=... i=... j=... checksum=... time=...`.

## Tests and measurements

- `bash run_all.sh` builds, runs the CPU checks and verifies the saved logs.
- `bash run_all.sh full` repeats all experiments, including profiling. It takes a long time.
- `make verify-logs` recomputes the medians and speedups from the logs.

## Folders

- `src/`: C++ and CUDA code
- `scripts/`: Python scripts for tests, experiments and plots

- `logs/`: raw results behind the numbers in my report
- `plots/`: report figures (`python3 scripts/make_figures.py` recreates them)
- `report/`: final report (PDF and Word)
- `repository.bundle`: Git snapshot from before the final report formatting and cleanup (`git clone repository.bundle`)

I used AI tools in this project. Details are in Appendix A of the report.

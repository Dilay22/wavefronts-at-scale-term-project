#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_DYNAMIC=FALSE
export OMP_NUM_THREADS=2
make all
make check
if [[ "${1:-quick}" == "full" ]]; then
  make openmp-experiments
  make mpi-experiments
  make cuda-experiments
  make extension-experiments
  make final-experiments
fi
make verify-logs

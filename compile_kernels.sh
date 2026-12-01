#!/bin/bash

#SBATCH -p general
#SBATCH -c 1
#SBATCH -o ptx.%j.out
#SBATCH -e ptx.%j.err
#SBATCH --time=00:01:00

# this is configured for the teachcs slurm cluster, to be run on the a4000s.

set -euo pipefail

NVCC=/usr/local/cuda/bin/nvcc

mkdir -p src/main/resources/ptx
$NVCC -ptx -arch=compute_86 kernels/elementwise.cu -o src/main/resources/ptx/elementwise.ptx
$NVCC -ptx -arch=compute_86 kernels/matmul.cu -o src/main/resources/ptx/matmul.ptx

echo "compiled :)"


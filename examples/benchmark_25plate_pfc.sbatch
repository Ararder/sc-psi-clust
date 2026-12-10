#!/bin/bash -l
#SBATCH --job-name=sc_psi_clust_bench
#SBATCH --partition=main
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/nvme/home/arvid/neon-ss3x/logs/slurm/%x_%j.out
#SBATCH --error=/mnt/nvme/home/arvid/neon-ss3x/logs/slurm/%x_%j.err
set -euo pipefail

SCANPY_PY="/mnt/nvme/home/arvid/zUMI-standard/.snakemake/conda/c0cf1e6afe553f5f178f5ce2994186a9_/bin/python"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMBA_NUM_THREADS=8

"$SCANPY_PY" /mnt/nvme/home/arvid/neon-ss3x/sc-psi-clust/examples/benchmark_25plate_pfc.py

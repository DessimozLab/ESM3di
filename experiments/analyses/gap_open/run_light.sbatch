#!/bin/bash
# The two light stages: the family benchmarks are 353-613 sequences each and the tree arm is quicktree on
# <=613 tips, so this needs few cores and finishes in well under an hour. Only scope_sweep.py is heavy.
#SBATCH --job-name=gap_light
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/scratch/fweikert/gap_open_light_%j.log
set -euo pipefail
PY=/users/fweikert/miniforge3/envs/esm3di/bin/python
cd /users/fweikert/ESM3di/experiments/analyses/gap_open
if [ ! -x /scratch/fweikert/envs/gapopen/bin/quicktree ]; then
    CONDA_PKGS_DIRS=/scratch/fweikert/conda_pkgs /users/fweikert/miniforge3/bin/conda create -y \
        -p /scratch/fweikert/envs/gapopen -c conda-forge -c bioconda quicktree
fi
echo "=============== 1. family sweep ==============="
$PY -u family_sweep.py
echo "=============== 2. tree sweep ================="
$PY -u tree_sweep.py
echo "light stages done"

#!/bin/bash
# The whole sweep on one CPU node. Every Foldseek search is cached on /scratch, so resubmitting after a
# timeout resumes rather than repeats.
#SBATCH --job-name=gap_open
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=/scratch/fweikert/gap_open_%j.log
set -euo pipefail

PY=/users/fweikert/miniforge3/envs/esm3di/bin/python
cd /users/fweikert/ESM3di/experiments/analyses/gap_open

# quicktree, for the tree arm: the snakemake conda env that `esm3di foldtree` installed was removed by a
# scratch cleanup. Same version and channel as workflow/envs/foldtree.yaml.
if [ ! -x /scratch/fweikert/envs/gapopen/bin/quicktree ]; then
    CONDA_PKGS_DIRS=/scratch/fweikert/conda_pkgs \
        /users/fweikert/miniforge3/bin/conda create -y -p /scratch/fweikert/envs/gapopen \
        -c conda-forge -c bioconda quicktree
fi

echo "=============== 1. family sweep (4 families, 3 methods, 6 gap-opens) ==============="
$PY -u family_sweep.py

echo "=============== 2. tree sweep (Flaviviridae fold trees + paired jackknife) ========="
$PY -u tree_sweep.py

echo "=============== 3. SCOPe sweep (full 15,966-domain set, 3 methods, 4 gap-opens) ==="
$PY -u scope_sweep.py

echo "all stages done"

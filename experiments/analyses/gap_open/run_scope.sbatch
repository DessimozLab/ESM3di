#!/bin/bash
# SCOPe guard on the 4,000-domain subset: 16x cheaper than the full set and fits the interactive QOS
# cpu-minute cap. The full 15,966-domain run is run_all.sbatch stage 3, queued on the cpu partition.
#SBATCH --job-name=gap_scope
#SBATCH --partition=interactive
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:30:00
#SBATCH --output=/scratch/fweikert/gap_open_scope_%j.log
set -euo pipefail
PY=/users/fweikert/miniforge3/envs/esm3di/bin/python
cd /users/fweikert/ESM3di/experiments/analyses/gap_open
$PY -u scope_sweep.py --subset
echo "scope subset done"

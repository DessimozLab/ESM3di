#!/bin/bash
#SBATCH --job-name=clustercmp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=11:45:00
#SBATCH --output=/scratch/fweikert/cluster_cmp/slurm_%j.out
#SBATCH --error=/scratch/fweikert/cluster_cmp/slurm_%j.out

# Stage 1 runs the whole pipeline on 7,468 proteins and asserts the output is sane; stage 2 only starts if
# it passed, so a broken pipeline costs minutes instead of a night. Both stages are resumable: every
# clustering run skips its own output if it already exists.
set -uo pipefail
PY=/users/fweikert/miniforge3/envs/esm3di/bin/python
D=/users/fweikert/ESM3di/experiments/analyses/cluster_comparison
export TOKENIZERS_PARALLELISM=false
# HF_HOME is left at its default: ~/.cache/huggingface is already a symlink to /scratch/fweikert/hf_cache,
# and run_clustering.py pins the published model snapshot by path, so nothing resolves against the hub.

echo "=== node $(hostname) | $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "NO GPU VISIBLE"; exit 1; }

echo
echo "################ STAGE 1: smoke test (7,468 proteins) ################"
export CLUSTER_CMP_WORK=/scratch/fweikert/cluster_cmp_smoke
$PY -I "$D/run_clustering.py" --threads 16 || { echo "STAGE 1 clustering FAILED"; exit 1; }
$PY -I "$D/compare_clusters.py"            || { echo "STAGE 1 comparison FAILED"; exit 1; }

$PY - <<'GATE' || { echo "STAGE 1 GATE FAILED - not starting the full run"; exit 1; }
import pandas as pd
from pathlib import Path
d = pd.read_csv(Path("/users/fweikert/ESM3di/experiments/analyses/cluster_comparison/results/cluster_agreement.csv"))
assert len(d) >= 8, f"only {len(d)} runs compared, expected >= 8"
assert d["ARI"].notna().all() and d["ARI"].between(-1, 1).all(), "ARI missing or out of range"
assert d["predicted clusters"].gt(1).all(), "a run produced a degenerate partition"
assert {"esm3di", "prostt5"} <= {r.split("_")[0] for r in d["run"]}, "an arm is missing"
print(f"GATE PASSED: {len(d)} runs, ARI {d['ARI'].min():.3f}-{d['ARI'].max():.3f}")
GATE

mv "$D/results/cluster_agreement.csv"             "$D/results/smoke_cluster_agreement.csv"             2>/dev/null
mv "$D/results/cluster_agreement_by_identity.csv" "$D/results/smoke_cluster_agreement_by_identity.csv" 2>/dev/null

echo
echo "################ STAGE 2: full set (54,493 proteins) ################"
export CLUSTER_CMP_WORK=/scratch/fweikert/cluster_cmp
$PY -I "$D/run_clustering.py" --threads 16 || { echo "STAGE 2 clustering FAILED"; exit 1; }
$PY -I "$D/compare_clusters.py"            || { echo "STAGE 2 comparison FAILED"; exit 1; }

echo
echo "=== done $(date) ==="

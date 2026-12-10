#!/bin/bash
#SBATCH --job-name=clustfollow
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/fweikert/cluster_cmp/slurm_followup_%j.out
#SBATCH --error=/scratch/fweikert/cluster_cmp/slurm_followup_%j.out

# Follow-up to job 21929240. No GPU is requested and none is needed: every 3Di prediction already exists as
# FASTA on scratch, so build_dbs() finds all four databases present and skips straight to clustering, and
# Foldseek/MMseqs2 clustering is CPU work throughout.
#
# Three gaps in the first pass are closed:
#   1. the amino-acid baseline, which was never run -- without it "ARI 0.51" cannot be called good or bad
#   2. the unmatched grid: esm3di@go12 was being compared against prostt5@go10, and there was no reference
#      arm at 1e-5 or at go12 to serve as the perturbation control
#   3. an external criterion that does not treat the structure clustering as ground truth
#
# Stage 1 runs the NEW code only (MMseqs2 arm, label check) on the 7,468-protein smoke set, so a bug costs
# minutes rather than the night. Stage 2 runs the full set. Everything is resumable: each clustering run
# skips its own output if it already exists, so a requeue picks up where it stopped.

set -uo pipefail
PY=/users/fweikert/miniforge3/envs/esm3di/bin/python
D=/users/fweikert/ESM3di/experiments/analyses/cluster_comparison
export TOKENIZERS_PARALLELISM=false

echo "=== node $(hostname) | $(date) | $(nproc) cpus ==="

module load gcc/11.5.0 mmseqs2/18-8cc5c 2>&1
command -v mmseqs >/dev/null || { echo "FATAL: mmseqs not on PATH after module load"; exit 1; }
echo "mmseqs: $(command -v mmseqs) $(mmseqs version)"

# The first pass's tables are regenerated in place by compare_clusters.py. Keep a copy so tomorrow's
# notebook can show that adding runs did not change the numbers for the runs that were already there.
mkdir -p "$D/results/firstpass"
for f in cluster_agreement cluster_agreement_by_identity; do
    [ -f "$D/results/$f.csv" ] && cp -n "$D/results/$f.csv" "$D/results/firstpass/$f.csv"
done
echo "first-pass results backed up to $D/results/firstpass/"

echo
echo "################ STAGE 1: smoke test of the new code (7,468 proteins) ################"
export CLUSTER_CMP_WORK=/scratch/fweikert/cluster_cmp_smoke
$PY -I "$D/run_mmseqs_aa.py" --threads 16 || { echo "STAGE 1 mmseqs FAILED"; exit 1; }
$PY -I "$D/external_labels.py"            || { echo "STAGE 1 label check FAILED"; exit 1; }

$PY - <<'GATE' || { echo "STAGE 1 GATE FAILED - not starting the full run"; exit 1; }
import os, sys
from pathlib import Path
import pandas as pd
W = Path(os.environ["CLUSTER_CMP_WORK"])
R = Path("/users/fweikert/ESM3di/experiments/analyses/cluster_comparison/results")

n = sum(1 for l in open(W / "aa.fasta") if l.startswith(">"))
tsvs = sorted(W.glob("clust_mmseqs_e*_cluster.tsv"))
assert len(tsvs) == 4, f"expected 4 mmseqs partitions, found {len(tsvs)}"
for t in tsvs:
    d = pd.read_table(t, header=None, names=["rep", "member"], dtype=str)
    assert d["member"].nunique() == n, f"{t.name}: covers {d['member'].nunique()} of {n}"
    k = d["rep"].nunique()
    assert 1 < k < n, f"{t.name}: degenerate partition, {k} clusters for {n} proteins"
    print(f"  {t.name}: {k} clusters, all {n} proteins covered")

e = pd.read_csv(R / "external_label_check.csv")
assert len(e) >= 4, f"label check produced only {len(e)} rows"
pct = e["label-discordant clusters (%)"]
assert pct.between(0, 100).all(), "discordance out of range"
assert e["clusters with >=2 labelled members"].gt(10).all(), "too few testable clusters to be meaningful"
print(f"GATE PASSED: {len(tsvs)} mmseqs arms, {len(e)} partitions label-checked, "
      f"discordance {pct.min():.1f}-{pct.max():.1f}%")
GATE

mv "$D/results/external_label_check.csv" "$D/results/smoke_external_label_check.csv" 2>/dev/null

echo
echo "################ STAGE 2: full set (54,493 proteins) ################"
export CLUSTER_CMP_WORK=/scratch/fweikert/cluster_cmp

echo "--- 2a: the five added Foldseek arms (the twelve existing ones are skipped) ---"
$PY -I "$D/run_clustering.py" --threads 16 || { echo "STAGE 2a FAILED"; exit 1; }

echo "--- 2b: amino-acid baseline ---"
$PY -I "$D/run_mmseqs_aa.py" --threads 16   || { echo "STAGE 2b FAILED"; exit 1; }

echo "--- 2c: agreement against the structure-derived partition, all arms ---"
$PY -I "$D/compare_clusters.py"             || { echo "STAGE 2c FAILED"; exit 1; }

echo "--- 2d: external label check, reference arms included ---"
$PY -I "$D/external_labels.py"              || { echo "STAGE 2d FAILED"; exit 1; }

echo
echo "################ FINAL CHECK ################"
$PY - <<'FINAL'
from pathlib import Path
import pandas as pd
R = Path("/users/fweikert/ESM3di/experiments/analyses/cluster_comparison/results")
a = pd.read_csv(R / "cluster_agreement.csv")
arms = {r.split("_")[0] for r in a["run"]}
print(f"{len(a)} runs compared, arms: {sorted(arms)}")
assert "mmseqs" in arms, "the amino-acid baseline is missing from the comparison"
assert len(a) >= 20, f"expected >= 20 runs, got {len(a)}"
assert a["ARI"].notna().all() and a["ARI"].between(-1, 1).all(), "ARI missing or out of range"

old = R / "firstpass/cluster_agreement.csv"
if old.exists():
    o = pd.read_csv(old).set_index("run")["ARI"]
    both = o.index.intersection(a.set_index("run").index)
    delta = (a.set_index("run").loc[both, "ARI"] - o.loc[both]).abs().max()
    print(f"max |ARI| change on the {len(both)} first-pass runs: {delta:.2e} (should be ~0)")
    assert delta < 1e-9, "a first-pass run's ARI moved -- the reference partition is not identical"

print()
cols = ["run", "ARI", "predicted clusters", "proteins in chimeric clusters (%)"]
print(a.sort_values("ARI", ascending=False)[cols].round(4).to_string(index=False))
FINAL

echo
echo "=== done $(date) ==="

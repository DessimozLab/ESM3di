#!/bin/bash
#SBATCH --job-name=clusttight
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/fweikert/cluster_cmp/slurm_tight_%j.out
#SBATCH --error=/scratch/fweikert/cluster_cmp/slurm_tight_%j.out

# Third pass. Finds the purity ceiling of the predicted-3Di arms in the 0-20% identity bin by extending the
# E-value sweep to 1e-7 and 1e-9, plus a reference arm at 1e-7 to keep the control scale alongside it.
# Purity, not recovery, is what decides whether a low-identity cluster can be handed to a tree builder.
# CPU only: every 3Di prediction already exists as FASTA, so build_dbs() skips straight to clustering.
set -uo pipefail
PY=/users/fweikert/miniforge3/envs/esm3di/bin/python
D=/users/fweikert/ESM3di/experiments/analyses/cluster_comparison
export TOKENIZERS_PARALLELISM=false
export CLUSTER_CMP_WORK=/scratch/fweikert/cluster_cmp

echo "=== node $(hostname) | $(date) ==="
module load gcc/11.5.0 mmseqs2/18-8cc5c 2>&1
command -v mmseqs >/dev/null || { echo "FATAL: mmseqs missing"; exit 1; }

$PY -I "$D/run_clustering.py" --threads 16 || { echo "clustering FAILED"; exit 1; }
$PY -I "$D/compare_clusters.py"            || { echo "comparison FAILED"; exit 1; }
$PY -I "$D/external_labels.py"             || { echo "label check FAILED"; exit 1; }

echo
echo "################ PURITY CEILING IN THE 0-20% BIN ################"
$PY - <<'FINAL'
from pathlib import Path
import pandas as pd
R = Path("/users/fweikert/ESM3di/experiments/analyses/cluster_comparison/results")
a = pd.read_csv(R / "cluster_agreement.csv")
assert len(a) >= 25, f"expected >= 25 runs, got {len(a)}"
assert a["ARI"].notna().all(), "ARI missing"
old = R / "firstpass/cluster_agreement.csv"
if old.exists():
    o = pd.read_csv(old).set_index("run")["ARI"]
    b = o.index.intersection(a.set_index("run").index)
    d = (a.set_index("run").loc[b, "ARI"] - o.loc[b]).abs().max()
    print(f"max |ARI| change on the {len(b)} first-pass runs: {d:.2e}")
    assert d < 1e-9, "a first-pass run moved"
s = pd.read_csv(R / "cluster_agreement_by_identity.csv")
s = s[s["identity bin"] == "0-20%"].copy()
s["arm"] = [r.split("_")[0] for r in s.run]
print(f"\n{len(a)} runs compared\n")
print(s.sort_values("mean purity", ascending=False)[
    ["run", "mean recovery", "mean purity", "fully recovered (%)"]].round(3).to_string(index=False))
FINAL
echo
echo "=== done $(date) ==="

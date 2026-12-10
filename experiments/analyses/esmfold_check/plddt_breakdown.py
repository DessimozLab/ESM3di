"""Is ESMFold uniformly wrong on these proteins, or only where it is unconfident?
Per-residue pLDDT comes from the B-factor column of the predicted PDBs."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ANALYSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSES / "capacity_probe")); sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
from probe import load_data
from prior_decoding import read_foldseek_ss

PDB = Path("/scratch/fweikert/esmfold/pdb")
ef = {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss("/scratch/fweikert/esmfold/esmfold_db").items()}
recs = {r["id"]: r for r in load_data()}


def ca_plddt(path):
    out = []
    for line in open(path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            out.append(float(line[60:66]))
    return np.array(out)


rows = []
for key, pred in ef.items():
    r = recs.get(key)
    if r is None or r["esm3di"] is None:
        continue
    p = ca_plddt(PDB / f"{key}.pdb")
    n = min(len(p), len(pred), len(r["ref"]), len(r["esm3di"]))
    p = p[:n]
    agree_ef = np.array([a == b for a, b in zip(r["ref"][:n], pred[:n])])
    agree_e3 = np.array([a == b for a, b in zip(r["ref"][:n], r["esm3di"][:n])])
    hi = p >= (0.70 if p.max() <= 1.5 else 70)
    rows.append({"family": r["family"], "protein": r["protein"],
                 "residues": n, "ESMFold confident (%)": 100 * float(hi.mean()),
                 "ESMFold agree (all)": float(agree_ef.mean()),
                 "ESMFold agree (confident)": float(agree_ef[hi].mean()) if hi.any() else np.nan,
                 "ESM3Di agree (all)": float(agree_e3.mean()),
                 "ESM3Di agree (same residues)": float(agree_e3[hi].mean()) if hi.any() else np.nan})
df = pd.DataFrame(rows)
df.to_csv("results/esmfold_plddt_breakdown.csv", index=False)
pd.set_option("display.width", 220)
g = df.groupby(["family", "protein"]).mean(numeric_only=True).round(3)
print(g.to_string())
print("\nproteins with ANY confident residues (pLDDT>=70):",
      f"{int((df['ESMFold confident (%)'] > 0).sum())} of {len(df)}")

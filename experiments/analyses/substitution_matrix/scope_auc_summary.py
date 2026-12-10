"""Aggregate the per-query ROC AUC / average precision produced by scope_auc.awk.

Reported three ways: per-query mean (comparable to the published sensitivity figure), group-balanced mean
(average within each SCOPe group first, then across groups), and the number of queries that actually have
both positives and negatives at that level.
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rescore_scope import classes

AUC = Path("/scratch/fweikert/scope_auc")
METHODS = {"ESM3Di": "esm3di", "Foldseek (structures)": "foldseek",
           "ProstT5": "prostt5", "MMseqs2": "mmseqs"}
GROUPCOL = {"family": "fa", "superfamily": "sf", "fold": "fo"}

cl = classes(True)
rows = []
for label, tag in METHODS.items():
    f = AUC / f"{tag}_auc.tsv"
    if not f.exists():
        print(f"  (missing: {f})")
        continue
    d = pd.read_csv(f, sep="\t", header=None,
                    names=["qid", "level", "auc", "ap", "npos", "nneg"])
    for level, col in GROUPCOL.items():
        s = d[d["level"] == level].copy()
        if s.empty:
            continue
        s["group"] = cl[col].reindex(s["qid"]).to_numpy()
        rows.append({"method": label, "level": level, "queries scored": len(s),
                     "ROC AUC (per query)": s["auc"].mean(),
                     "ROC AUC (group-balanced)": s.groupby("group")["auc"].mean().mean(),
                     "AUPRC (per query)": s["ap"].mean(),
                     "AUPRC (group-balanced)": s.groupby("group")["ap"].mean().mean(),
                     "median positives/query": int(s["npos"].median())})
out = pd.DataFrame(rows)
out.to_csv(HERE / "results/scope_auc_summary.csv", index=False)
pd.set_option("display.width", 240)
for level in GROUPCOL:
    d = out[out.level == level]
    if d.empty:
        continue
    print(f"\n=== {level} ===")
    print(d.drop(columns="level").round(4).to_string(index=False))

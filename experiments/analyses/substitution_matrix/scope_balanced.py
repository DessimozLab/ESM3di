"""Family-balanced averaging of the SCOPe sensitivity metric.

The published figure averages the per-query fraction over queries. SCOPe viral family sizes span 2 to
12,447, so that mean is driven by how many *queries* sit in large easy families rather than by how many
*families* are recovered. Averaging within each group first, then across groups, removes that weighting.
"""
import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rescore_scope import classes

SCOPE = Path("/scratch/fweikert/data/scope_benchmark/scope")
METHODS = {"ESM3Di": "esm3di", "Foldseek (structures)": "foldseek",
           "ProstT5": "prostt5", "MMseqs2": "mmseqs"}
LEVELS = {"family": ("fam", "fa"), "superfamily": ("sup", "sf"), "fold": ("fol", "fo")}

cl = classes(True)
rows = []
for label, tag in METHODS.items():
    for level, (suffix, col) in LEVELS.items():
        f = SCOPE / f"scope40_viral_{tag}_{suffix}.tsv"
        if not f.exists():
            continue
        d = pd.read_csv(f, sep="\t", header=None, names=["qid", "tp", "total", "fraction"])
        d["group"] = cl[col].reindex(d["qid"]).to_numpy()
        rows.append({"method": label, "level": level, "queries": len(d),
                     "groups": d["group"].nunique(),
                     "per-query mean (published)": d["fraction"].mean(),
                     "group-balanced mean": d.groupby("group")["fraction"].mean().mean(),
                     "median group size": int(d.groupby("group").size().median()),
                     "largest group": int(d.groupby("group").size().max())})
out = pd.DataFrame(rows)
out.to_csv(HERE / "results/scope_balanced.csv", index=False)
pd.set_option("display.width", 220)
for level in LEVELS:
    d = out[out.level == level]
    print(f"\n=== {level} ===")
    print(d[["method", "queries", "groups", "per-query mean (published)", "group-balanced mean",
             "median group size", "largest group"]].round(4).to_string(index=False))

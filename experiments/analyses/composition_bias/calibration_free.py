"""Calibration-free comparison: set each method's threshold from its OWN non-homologous background,
then ask how many distant homologues it recovers. Removes the E-value miscalibration from the picture."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
exec(open("mask_and_rescore.py").read().split("# --- run ---")[0])

REF = {"flavi": "/scratch/fweikert/data/bfvd_overlap/3di/af2",
       "rhabdo": "/scratch/fweikert/viro3d/rhabdo/ColabFold/db",
       "picorna": "/scratch/fweikert/viro3d/picorna/ColabFold/db"}
SRC = {"ColabFold 3Di": lambda tag: Path("/scratch/fweikert/searchable") / f"{tag}_ColabFold.tsv",
       "ESM3Di": lambda tag: Path("/scratch/fweikert/searchable") / f"{tag}_ESM3Di.tsv",
       "ESM3Di, mask runs >=8": lambda tag: WORK / f"{tag}_mask_runs_ge8.tsv",
       "ESM3Di, mask runs >=5": lambda tag: WORK / f"{tag}_mask_runs_ge5.tsv"}
ALNCOLS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits qaln taln".split()

FAM = families()
rows = []
for family, tag in TAGS.items():
    protein_map, group_map, _, _, _ = FAM[family]
    ids = sorted(k.removesuffix(".pdb") for k in read_foldseek_ss(ESM[tag]) if
                 k.removesuffix(".pdb") in protein_map)
    pos = {x: i for i, x in enumerate(ids)}
    n = len(ids)
    protein = np.array([protein_map[k] for k in ids]); group = np.array([group_map[k] for k in ids])
    iu = np.triu_indices(n, 1)
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (group[:, None] == group[None, :])[iu]
    distant, other = same_p & ~same_g, ~same_p

    for label, getter in SRC.items():
        path = getter(tag)
        if not Path(path).exists():
            continue
        names = ALNCOLS if "searchable" in str(path) else COLUMNS
        t = pd.read_table(path, header=None, names=names, usecols=range(len(COLUMNS)),
                          dtype={"query": str, "target": str})
        for c in ("query", "target"):
            t[c] = t[c].str.removesuffix(".pdb")
        t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
        B = np.zeros((n, n))
        B[t["query"].map(pos).to_numpy().astype(int), t["target"].map(pos).to_numpy().astype(int)] = t["bits"].to_numpy()
        pair_b = np.maximum(B[iu], B.T[iu])          # best-scoring direction, for a pure score comparison
        bg, tp = pair_b[other], pair_b[distant]
        for q in (100.0, 99.9):
            thr = np.percentile(bg, q)
            rows.append({"family": family, "method": label, "background percentile": q,
                         "bitscore threshold": float(thr),
                         "distant homologues recovered (%)": 100 * float((tp > thr).mean()),
                         "background pairs above (count)": int((bg > thr).sum()),
                         "background mean bits": float(bg.mean()),
                         "background p99 bits": float(np.percentile(bg, 99))})
out = pd.DataFrame(rows)
out.to_csv("calibration_free.csv", index=False)
pd.set_option("display.width", 200)
for q in (100.0, 99.9):
    print(f"\n=== threshold = {q} percentile of each method's own non-homologous background ===")
    print(out[out["background percentile"] == q].pivot_table(
        index="family", columns="method",
        values=["bitscore threshold", "distant homologues recovered (%)"]).round(1).to_string())

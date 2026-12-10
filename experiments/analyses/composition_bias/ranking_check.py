"""Does the E-value miscalibration distort the benchmark itself? Score sensitivity to the first false
positive by RAW BITSCORE ranking instead of by E-value. If they agree, Foldseek's mis-estimated Gumbel
parameters are cosmetic for the benchmark; if they differ, part of the measured gap is calibration."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
exec(open("mask_and_rescore.py").read().split("# --- run ---")[0])

SRC = Path("/scratch/fweikert/searchable")
ALNCOLS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits qaln taln".split()
FAM = families()
rows = []
for family, tag in TAGS.items():
    protein_map, group_map, _, _, _ = FAM[family]
    ids = sorted(k.removesuffix(".pdb") for k in read_foldseek_ss(ESM[tag])
                 if k.removesuffix(".pdb") in protein_map)
    pos = {x: i for i, x in enumerate(ids)}; n = len(ids)
    protein = np.array([protein_map[k] for k in ids]); group = np.array([group_map[k] for k in ids])
    full_d = (protein[:, None] == protein[None, :]) & (group[:, None] != group[None, :])
    full_o = protein[:, None] != protein[None, :]
    iu = np.triu_indices(n, 1)

    for method in ("ESM3Di", "ColabFold"):
        t = pd.read_table(SRC / f"{tag}_{method}.tsv", header=None, names=ALNCOLS,
                          dtype={"query": str, "target": str})
        for c in ("query", "target"):
            t[c] = t[c].str.removesuffix(".pdb")
        t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
        qi = t["query"].map(pos).to_numpy().astype(int); ti = t["target"].map(pos).to_numpy().astype(int)
        E = np.full((n, n), np.inf); E[qi, ti] = t["evalue"].to_numpy()
        B = np.full((n, n), -np.inf); B[qi, ti] = t["bits"].to_numpy()
        hit = np.zeros((n, n), bool); hit[qi, ti] = True
        out = {}
        for name, M, low in (("E-value", E, True), ("bitscore", B, False)):
            pair = np.where(hit[iu], M[iu], M.T[iu])
            S = np.full((n, n), np.inf if low else -np.inf)
            S[iu] = pair; S.T[iu] = pair
            if low:
                sens = [np.mean(S[i, full_d[i]] < S[i, full_o[i]].min()) if full_d[i].any() else np.nan
                        for i in range(n)]
            else:
                sens = [np.mean(S[i, full_d[i]] > S[i, full_o[i]].max()) if full_d[i].any() else np.nan
                        for i in range(n)]
            out[name] = np.array(sens)
        ok = ~np.isnan(out["E-value"])
        rows.append({"family": family, "method": method, "protein": np.nan,
                     "sens (E-value ranking)": float(np.nanmean(out["E-value"])),
                     "sens (bitscore ranking)": float(np.nanmean(out["bitscore"])),
                     "difference": float(np.nanmean(out["bitscore"] - out["E-value"])),
                     "queries where they differ (%)": 100 * float(
                         np.mean(np.abs(out["bitscore"][ok] - out["E-value"][ok]) > 1e-9))})
        for p_ in sorted(set(protein)):
            m = (protein == p_) & ok
            rows.append({"family": family, "method": method, "protein": p_,
                         "sens (E-value ranking)": float(np.nanmean(out["E-value"][m])),
                         "sens (bitscore ranking)": float(np.nanmean(out["bitscore"][m])),
                         "difference": float(np.nanmean(out["bitscore"][m] - out["E-value"][m])),
                         "queries where they differ (%)": np.nan})
df = pd.DataFrame(rows)
df.to_csv("results/ranking_evalue_vs_bits.csv", index=False)
pd.set_option("display.width", 200)
print("=== family level ===")
print(df[df.protein.isna()].drop(columns="protein").round(4).to_string(index=False))
print("\n=== per protein ===")
print(df[df.protein.notna()].drop(columns="queries where they differ (%)").round(4).to_string(index=False))

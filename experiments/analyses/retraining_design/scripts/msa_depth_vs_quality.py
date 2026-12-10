"""Does MSA depth (a proxy for how well a family is represented in sequence databases) predict 3Di quality?"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
R = Path("/users/fweikert/ESM3di/experiments/analyses")
sys.path.insert(0, str(R / "state_prior_decoding"))
from prior_decoding import read_foldseek_ss
SCR = Path("/tmp/claude-261095/-users-fweikert-ESM3di/2cac4784-66c3-4d75-9875-c5167d29f527/scratchpad")
VIRO = Path("/scratch/fweikert/viro3d")
strip = lambda s: s.removesuffix(".pdb")
ca = lambda p: np.array([float(l[60:66]) for l in open(p) if l.startswith("ATOM") and l[12:16].strip() == "CA"])

rows = []
for fam, selfile, refdb, esmdb in [
        ("Rhabdoviridae", "selection.csv", "rhabdo/ColabFold/db", "rhabdo/ESM3Di/db"),
        ("Picornaviridae", "selection_picornaviridae.csv", "picorna/ColabFold/db", "picorna/ESM3Di/db")]:
    sel = pd.read_csv(VIRO / selfile); sel = sel[sel["ICTV Family"] == fam]
    ref = {strip(k): v for k, v in read_foldseek_ss(VIRO / refdb).items()}
    esm = {strip(k): v for k, v in read_foldseek_ss(VIRO / esmdb).items()}
    for r in sel.itertuples(index=False):
        i = r._1 if hasattr(r, "_1") else getattr(r, "Viro3D ID", None)
        i = dict(zip(sel.columns, r))["Viro3D ID"]
        if i not in ref or i not in esm or len(ref[i]) != len(esm[i]):
            continue
        pl = ca(VIRO / "pdb" / f"{i}.pdb")
        a = np.frombuffer(ref[i].encode(), np.uint8); b = np.frombuffer(esm[i].encode(), np.uint8)
        if len(pl) != len(a):
            continue
        hi = pl >= 70
        d = dict(zip(sel.columns, r))
        rows.append({"family": fam, "protein": d["protein"], "id": i,
                     "msa depth": d["ColabFold median MSA depth"], "length": d["Protein Length"],
                     "pLDDT": d["ColabFold pLDDT"], "identity": (a == b).mean(),
                     "identity (confident)": (a[hi] == b[hi]).mean() if hi.any() else np.nan,
                     "confident (%)": 100 * hi.mean()})
t = pd.DataFrame(rows).dropna(subset=["identity (confident)"])
t["log depth"] = np.log10(t["msa depth"].clip(lower=1))
print(f"{len(t)} individual proteins, MSA depth {t['msa depth'].min():.0f}-{t['msa depth'].max():.0f} (median {t['msa depth'].median():.0f})\n")

print("== Spearman of log MSA depth with per-residue identity (confident residues), within each protein class")
per = []
for (fam, p), b in t.groupby(["family", "protein"]):
    per.append({"family": fam, "protein": p, "n": len(b),
                "median depth": b["msa depth"].median(), "median identity": b["identity (confident)"].median(),
                "r(depth, identity)": b[["log depth", "identity (confident)"]].corr("spearman").iloc[0, 1],
                "r(pLDDT, identity)": b[["pLDDT", "identity (confident)"]].corr("spearman").iloc[0, 1],
                "r(length, identity)": b[["length", "identity (confident)"]].corr("spearman").iloc[0, 1]})
per = pd.DataFrame(per)
prev = pd.read_csv(SCR / "searchable_all.csv")
per = per.merge(prev[["family", "protein", "gap", "alignment recovery"]], on=["family", "protein"]).sort_values("gap")
pd.set_option("display.width", 230)
print(per.round(3).to_string(index=False))

# pooled within-class: rank-normalise inside each class, then correlate
z = t.copy()
for c in ["log depth", "identity (confident)", "pLDDT", "length"]:
    z[c] = z.groupby(["family", "protein"])[c].rank(pct=True)
print("\n== pooled within-class (rank-normalised inside each protein class, n=%d)" % len(z))
for c in ["log depth", "pLDDT", "length"]:
    print(f"  {c:12s} vs identity  Spearman {z[[c, 'identity (confident)']].corr('spearman').iloc[0,1]:+.3f}")

print("\n== class level (n=%d classes)" % len(per))
for c in ["median depth"]:
    print(f"  {c} vs gap               Spearman {per[[c, 'gap']].corr('spearman').iloc[0,1]:+.2f}")
    print(f"  {c} vs alignment recovery Spearman {per[[c, 'alignment recovery']].corr('spearman').iloc[0,1]:+.2f}")
    print(f"  {c} vs median identity    Spearman {per[[c, 'median identity']].corr('spearman').iloc[0,1]:+.2f}")
t.to_csv(SCR / "coverage_per_protein.csv", index=False); per.to_csv(SCR / "coverage_per_class.csv", index=False)

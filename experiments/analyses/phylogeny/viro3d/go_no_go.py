"""Go/no-go check per family: identity of distant pairs and ColabFold-3Di detection (prepare_viro3d.py, step 3).
Usage: python go_no_go.py ALLVALL_TSV [SELECTION_CSV]
  e.g. /scratch/fweikert/viro3d/colabfold/allvall.tsv (Rhabdoviridae and Paramyxoviridae, selection.csv) or
  /scratch/fweikert/viro3d/phenui/ColabFold/allvall.tsv /scratch/fweikert/viro3d/selection_phenuiviridae.csv"""
import sys, numpy as np, pandas as pd
sel = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else "/scratch/fweikert/viro3d/selection.csv").set_index("Viro3D ID")
C = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits".split()
t = pd.read_table(sys.argv[1], header=None, names=C)
for c in ("query", "target"):
    t[c] = t[c].str.removesuffix(".pdb")
t = t[t["query"] != t["target"]]
for fam, s in sel.groupby("ICTV Family"):
    ids = list(s.index); pos = {x: i for i, x in enumerate(ids)}; n = len(ids)
    E = np.full((n, n), np.inf); F = np.full((n, n), np.nan)
    tt = t[t["query"].isin(pos) & t["target"].isin(pos)]
    qi, ti = tt["query"].map(pos).to_numpy(), tt["target"].map(pos).to_numpy()
    E[qi, ti] = tt["evalue"]; F[qi, ti] = 100 * tt["fident"]
    prot, gen = s["protein"].to_numpy(), s["ICTV Genus"].to_numpy()
    same_p = prot[:, None] == prot[None, :]; same_g = gen[:, None] == gen[None, :]
    distant = same_p & ~same_g; other = ~same_p
    np.fill_diagonal(distant, False)
    idv = F[distant]
    print(f"== {fam}: {n} proteins; distant pairs {distant.sum()//2}; identity of distant pairs (Foldseek fident, aligned): "
          f"median {np.nanmedian(idv):.1f}%, <20% {np.nanmean(idv < 20)*100:.0f}%, <25% {np.nanmean(idv < 25)*100:.0f}%, unaligned {np.isnan(idv).mean()*100:.0f}%")
    sens = []
    for i in range(n):
        if distant[i].any():
            sens.append(np.mean(E[i, distant[i]] < E[i, other[i]].min()))
    det = np.mean(E[distant] < 1e-3)
    print(f"   sensitivity to 1st FP {np.mean(sens):.3f}; distant detected at E<1e-3 {det*100:.1f}%; other-protein pairs E<1e-3: {(E[other] < 1e-3).sum()//1}")
    for p_ in sorted(set(prot)):
        m = prot == p_
        dv = distant[m][:, m]; Ev = E[m][:, m]
        print(f"   {p_}: distant detected {np.mean(Ev[dv] < 1e-3)*100:.0f}%, median id {np.nanmedian(F[m][:, m][dv]):.0f}%")

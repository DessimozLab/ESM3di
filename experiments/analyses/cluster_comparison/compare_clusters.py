"""Compare each predicted-3Di clustering against the structure-derived one.

Reported per run:
  ARI / NMI / V-measure      partition agreement, computed sparsely (no sklearn in this environment)
  homogeneity, completeness  the two halves of V: splitting versus merging
  chimerism                  predicted clusters spanning more than one reference cluster, and the share of
                             proteins in them -- the failure mode that matters for a triage pipeline, since a
                             chimeric cluster yields a tree over unrelated proteins
  split rate                 the opposite: reference clusters broken across several predicted clusters
  recovery / purity          per reference cluster, the largest share of its members landing in one predicted
                             cluster, and how much of that predicted cluster they make up

Everything is also reported stratified by the median within-cluster amino-acid identity of the reference
cluster, because the pipeline this informs only acts on clusters at or below the twilight zone.
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd

WORK = Path(os.environ.get("CLUSTER_CMP_WORK", "/scratch/fweikert/cluster_cmp"))
HERE = Path(__file__).resolve().parent
BINS = [(0, 20), (20, 30), (30, 50), (50, 101)]


def load_partition(tsv, order):
    d = pd.read_table(tsv, header=None, names=["rep", "member"], dtype=str)
    m = dict(zip(d["member"], d["rep"]))
    missing = [x for x in order if x not in m]
    if missing:
        raise ValueError(f"{tsv}: {len(missing)} proteins absent from the clustering, e.g. {missing[:3]}")
    return pd.Categorical([m[x] for x in order]).codes


def partition_metrics(ref, pred):
    df = pd.DataFrame({"r": ref, "p": pred})
    n = len(df)
    nij = df.groupby(["r", "p"]).size()
    ai = df.groupby("r").size()
    bj = df.groupby("p").size()
    comb = lambda x: x * (x - 1) / 2.0
    s_nij, s_ai, s_bj, tot = comb(nij.to_numpy()).sum(), comb(ai.to_numpy()).sum(), comb(bj.to_numpy()).sum(), comb(n)
    exp = s_ai * s_bj / tot
    ari = (s_nij - exp) / (0.5 * (s_ai + s_bj) - exp)
    pa, pb, pij = ai / n, bj / n, nij / n
    Hr = float(-(pa * np.log(pa)).sum()); Hp = float(-(pb * np.log(pb)).sum())
    pi = pa.reindex(nij.index.get_level_values("r")).to_numpy()
    pj = pb.reindex(nij.index.get_level_values("p")).to_numpy()
    mi = float((pij.to_numpy() * np.log(pij.to_numpy() / (pi * pj))).sum())
    hom = mi / Hr if Hr > 0 else 1.0
    com = mi / Hp if Hp > 0 else 1.0
    v = 2 * hom * com / (hom + com) if (hom + com) > 0 else 0.0
    return {"ARI": float(ari), "NMI": mi / np.sqrt(Hr * Hp) if Hr * Hp > 0 else 0.0,
            "V-measure": v, "homogeneity": hom, "completeness": com}


def structure_metrics(ref, pred):
    df = pd.DataFrame({"r": ref, "p": pred})
    per_pred = df.groupby("p")["r"].agg(["nunique", "size"])
    per_ref = df.groupby("r")["p"].agg(["nunique", "size"])
    chim = per_pred["nunique"] > 1
    spl = per_ref["nunique"] > 1
    best = df.groupby(["r", "p"]).size().rename("k").reset_index()
    top = best.sort_values("k").groupby("r").tail(1).set_index("r")
    rec = (top["k"] / per_ref["size"]).rename("recovery")
    pur = (top["k"] / per_pred["size"].reindex(top["p"]).to_numpy()).rename("purity")
    return ({"predicted clusters": int(len(per_pred)), "reference clusters": int(len(per_ref)),
             "chimeric predicted clusters (%)": 100 * float(chim.mean()),
             "proteins in chimeric clusters (%)": 100 * float(per_pred.loc[chim, "size"].sum() / len(df)),
             "split reference clusters (%)": 100 * float(spl.mean()),
             "predicted singletons (%)": 100 * float((per_pred["size"] == 1).mean()),
             "reference singletons (%)": 100 * float((per_ref["size"] == 1).mean())},
            pd.DataFrame({"recovery": rec, "purity": pur, "size": per_ref["size"]}))


def cluster_identity(ref_labels, ids):
    """Median within-cluster amino-acid identity per reference cluster, from the prefiltered search."""
    f = WORK / "ref_identity.tsv"
    lab = dict(zip(ids, ref_labels))
    t = pd.read_table(f, header=None, usecols=[0, 1, 2],
                      names=["query", "target", "fident"], dtype={"query": str, "target": str})
    t = t[t["query"] != t["target"]]
    t["rq"] = t["query"].map(lab); t["rt"] = t["target"].map(lab)
    t = t[t["rq"].notna() & (t["rq"] == t["rt"])]
    return (100 * t.groupby("rq")["fident"].median()).rename("median identity (%)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="reference_e0.001_go10")
    a = ap.parse_args()
    sel = pd.read_csv(WORK / "selection.csv")
    ids = list(sel["id"])
    ref = load_partition(WORK / f"clust_{a.reference}_cluster.tsv", ids)
    ident = cluster_identity(ref, ids)
    plddt = pd.DataFrame({"r": ref, "plddt": sel["plddt"].to_numpy()}).groupby("r")["plddt"].mean().rename("mean pLDDT")
    sizes = pd.Series(ref).value_counts()
    multi = sizes[sizes > 1]
    want = int((multi * (multi - 1) / 2).sum())
    got = int(ident.notna().sum())
    print(f"within-cluster identity measured for {got} of {len(multi)} multi-member reference clusters "
          f"({want} within-cluster pairs exist); clusters without a measurement are dropped from the "
          f"stratification\n")

    rows, strat = [], []
    for tsv in sorted(WORK.glob("clust_*_cluster.tsv")):
        tag = tsv.name[len("clust_"):-len("_cluster.tsv")]
        if tag == a.reference:
            continue
        pred = load_partition(tsv, ids)
        m = partition_metrics(ref, pred)
        # singletons agree trivially in both partitions and would dominate every index, so the same
        # metrics are also computed over proteins that are not alone in the reference
        ref_sizes = pd.Series(ref).map(pd.Series(ref).value_counts())
        keep = (ref_sizes > 1).to_numpy()
        m_ns = {f"{k} (non-singleton)": v for k, v in
                partition_metrics(ref[keep], pred[keep]).items()} if keep.sum() > 1 else {}
        s, per_ref = structure_metrics(ref, pred)
        rows.append({"run": tag, **m, **m_ns, **s})
        per_ref = per_ref.join(ident).join(plddt)
        per_ref = per_ref[per_ref["size"] >= 2]
        for lo, hi in [(0, 70), (70, 101)]:
            sub = per_ref[(per_ref["mean pLDDT"] >= lo) & (per_ref["mean pLDDT"] < hi)]
            if len(sub):
                strat.append({"run": tag, "identity bin": f"pLDDT {lo}-{hi}", "reference clusters": len(sub),
                              "mean recovery": float(sub["recovery"].mean()),
                              "mean purity": float(sub["purity"].mean()),
                              "fully recovered (%)": 100 * float((sub["recovery"] == 1).mean())})
        for lo, hi in BINS:
            sub = per_ref[(per_ref["median identity (%)"] >= lo) & (per_ref["median identity (%)"] < hi)]
            if len(sub):
                strat.append({"run": tag, "identity bin": f"{lo}-{hi}%", "reference clusters": len(sub),
                              "mean recovery": float(sub["recovery"].mean()),
                              "mean purity": float(sub["purity"].mean()),
                              "fully recovered (%)": 100 * float((sub["recovery"] == 1).mean())})
    main_t, strat_t = pd.DataFrame(rows), pd.DataFrame(strat)
    (HERE / "results").mkdir(exist_ok=True)
    main_t.to_csv(HERE / "results/cluster_agreement.csv", index=False)
    strat_t.to_csv(HERE / "results/cluster_agreement_by_identity.csv", index=False)
    pd.set_option("display.width", 240)
    print(f"reference partition: {a.reference}\n")
    print(main_t.round(4).to_string(index=False))
    print("\nby within-cluster amino-acid identity of the reference cluster:\n")
    print(strat_t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

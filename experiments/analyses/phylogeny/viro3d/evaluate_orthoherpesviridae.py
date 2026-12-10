"""Distant-homologue benchmark on Orthoherpesviridae core proteins (Viro3D ColabFold models), scored as
../flaviviridae/flaviviridae_group_auc.ipynb: distant homologues = same protein, other genus; negatives = pairs
of different proteins. Inputs are made by prepare_viro3d.py (under /scratch, not tracked)."""

from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/scratch/fweikert/viro3d")
RESULTS = Path(__file__).resolve().parent / "results"
METHODS = ["ColabFold", "ESM3Di", "ProstT5", "MMseqs2"]
COLUMNS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits".split()
TWILIGHT = (20, 35)
DETECTION_EVALUE = 1e-3
BOOTSTRAPS = 200


def main():
    RESULTS.mkdir(exist_ok=True)
    sel = pd.read_csv(WORK / "selection_orthoherpesviridae.csv")
    sel = sel[sel["ICTV Family"] == "Orthoherpesviridae"].sort_values("Viro3D ID").reset_index(drop=True)
    ids = list(sel["Viro3D ID"])
    n = len(ids)
    pos = {x: i for i, x in enumerate(ids)}
    protein, genus = sel["protein"].to_numpy(), sel["ICTV Genus"].to_numpy()
    iu = np.triu_indices(n, 1)
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (genus[:, None] == genus[None, :])[iu]
    distant, other, close = same_p & ~same_g, ~same_p, same_p & same_g

    def matrices(method):
        t = pd.read_table(WORK / "orthohe" / method / "allvall.tsv", header=None, names=COLUMNS, dtype={"query": str, "target": str})
        for c in ("query", "target"):
            t[c] = t[c].str.removesuffix(".pdb")
        t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
        E, F = np.full((n, n), np.inf), np.zeros((n, n))
        qi, ti = t["query"].map(pos).to_numpy(), t["target"].map(pos).to_numpy()
        E[qi, ti], F[qi, ti] = t["evalue"], t["fident"]
        return E, F

    mats = {m: matrices(m) for m in METHODS}
    # pair score: the hit of the first sequence against the second, else the reverse (as the flavi notebook)
    pair_e = {m: np.where(np.isfinite(E[iu]), E[iu], E.T[iu]) for m, (E, F) in mats.items()}
    pair_f = {m: np.where(E[iu] < np.inf, F[iu], F.T[iu]) for m, (E, F) in mats.items()}
    # identity reference: amino-acid identity over the ColabFold structure-guided alignment
    identity = 100 * pair_f["ColabFold"]

    rng = np.random.default_rng(0)
    samples = [rng.multinomial(n, np.full(n, 1 / n)) for _ in range(BOOTSTRAPS)]
    wpairs = [(c[iu[0]] * c[iu[1]]).astype(float) for c in samples]

    def wauc(score, positive, mask, w=None):
        w = mask.astype(float) if w is None else w * mask
        u, r = np.unique(score, return_inverse=True)
        p_ = np.bincount(r, weights=w * positive, minlength=len(u))
        q_ = np.bincount(r, weights=w * ~positive, minlength=len(u))
        below = np.cumsum(q_) - q_
        return float(np.sum(p_ * (below + q_ / 2)) / (p_.sum() * q_.sum()))

    def auc_ci(score, positive, mask):
        boot = [wauc(score, positive, mask, w) for w in wpairs]
        return wauc(score, positive, mask), np.percentile(boot, 2.5), np.percentile(boot, 97.5), np.array(boot)

    rows, boots = [], {}
    mask_d = distant | other
    for m in METHODS:
        a, lo, hi, b = auc_ci(-pair_e[m], distant, mask_d)
        boots[m] = b
        rows.append({"method": m, "distant AUC (E-value)": a, "CI low": lo, "CI high": hi,
                     "distant detected at E<1e-3 (%)": 100 * np.mean(pair_e[m][distant] < DETECTION_EVALUE),
                     "other-protein pairs E<1e-3": int((pair_e[m][other] < DETECTION_EVALUE).sum()),
                     "close AUC (fident, same vs other genus)": wauc(pair_f[m], close, same_p)})
    main_table = pd.DataFrame(rows).set_index("method")
    diffs = pd.DataFrame([{"comparison": f"ESM3Di - {o}", "difference": main_table.loc["ESM3Di", "distant AUC (E-value)"] - main_table.loc[o, "distant AUC (E-value)"],
                           "CI low": np.percentile(boots["ESM3Di"] - boots[o], 2.5), "CI high": np.percentile(boots["ESM3Di"] - boots[o], 97.5)}
                          for o in ("ColabFold", "ProstT5", "MMseqs2")]).set_index("comparison")

    # sensitivity up to the first false positive, per query
    full_d = (protein[:, None] == protein[None, :]) & (genus[:, None] != genus[None, :])
    full_o = protein[:, None] != protein[None, :]
    sens = {}
    for m in METHODS:
        S = np.full((n, n), np.inf)
        S[iu] = pair_e[m]; S.T[iu] = pair_e[m]
        sens[m] = np.array([np.mean(S[i, full_d[i]] < S[i, full_o[i]].min()) if full_d[i].any() else np.nan for i in range(n)])
    ok = ~np.isnan(sens["ESM3Di"])
    draws = [rng.integers(0, ok.sum(), ok.sum()) for _ in range(BOOTSTRAPS)]
    for m in METHODS:
        v = sens[m][ok]
        bm = [v[d].mean() for d in draws]
        main_table.loc[m, "sensitivity to 1st FP"] = v.mean()
        main_table.loc[m, "sens CI low"], main_table.loc[m, "sens CI high"] = np.percentile(bm, 2.5), np.percentile(bm, 97.5)

    per_protein = []
    for p_ in sorted(set(protein)):
        in_p = distant & (protein[iu[0]] == p_)
        for m in METHODS:
            per_protein.append({"protein": p_, "method": m, "pairs": int(in_p.sum()),
                                "AUC": wauc(-pair_e[m], in_p, in_p | other),
                                "detected (%)": 100 * np.mean(pair_e[m][in_p] < DETECTION_EVALUE),
                                "sensitivity to 1st FP": np.nanmean(sens[m][protein == p_]),
                                "median identity (%)": np.median(identity[in_p])})
    per_protein = pd.DataFrame(per_protein).set_index(["protein", "method"])

    bins = {"below 20%": (0, 20), "20-35%": TWILIGHT, "35% or more": (35, 101)}
    by_id = []
    for label, (lo_, hi_) in bins.items():
        in_b = distant & (identity >= lo_) & (identity < hi_)
        for m in METHODS:
            by_id.append({"identity": label, "method": m, "pairs": int(in_b.sum()),
                          "AUC": wauc(-pair_e[m], in_b, in_b | other),
                          "detected (%)": 100 * np.mean(pair_e[m][in_b] < DETECTION_EVALUE)})
    by_id = pd.DataFrame(by_id).set_index(["identity", "method"])

    ident = pd.DataFrame({"kind": np.select([close, distant], ["same genus", "other genus"], "other protein"), "identity": identity})
    ident = ident[ident["kind"] != "other protein"].groupby("kind")["identity"].describe(percentiles=[0.25, 0.5, 0.75])
    ident["below 20% (%)"] = [100 * np.mean(identity[(close if k == "same genus" else distant)] < 20) for k in ident.index]

    print(f"{n} proteins, {len(set(genus))} genera; pairs: distant {distant.sum()}, close {close.sum()}, other protein {other.sum()}")
    print("\n== identity (ColabFold structure-guided alignment)\n", ident.round(1).to_string())
    print("\n== main\n", main_table.round(3).to_string())
    print("\n== ESM3Di differences (distant AUC)\n", diffs.round(3).to_string())
    print("\n== per protein\n", per_protein.round(3).unstack("method").to_string())
    print("\n== by identity\n", by_id.round(3).unstack("method").to_string())
    for name, frame in [("identity", ident), ("distant_homologs", main_table), ("auc_differences", diffs),
                        ("per_protein", per_protein), ("by_identity", by_id)]:
        frame.round(4).to_csv(RESULTS / f"orthoherpesviridae_{name}.csv")


if __name__ == "__main__":
    main()

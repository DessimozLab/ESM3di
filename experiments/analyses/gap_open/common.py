"""Shared inputs and scoring for the gap-open sweep.

Four viral-family distant-homologue benchmarks, three 3Di sources each (structure-derived, ESM3Di, ProstT5),
rebuilt from (amino acids, 3Di string) pairs so that every method is searched over an identical id set.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ANALYSES = Path("/users/fweikert/ESM3di/experiments/analyses")
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
from prior_decoding import read_foldseek_ss, read_fasta          # noqa: E402
from monophyly import glycoprotein_labels                        # noqa: E402
from esm3di.inference.foldseek_db import write_foldseek_db        # noqa: E402

FOLDSEEK = "/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/866b21b8980960999ad4b71443d8f6bd_/bin/foldseek"
VIRO = Path("/scratch/fweikert/viro3d")
WORK = Path("/scratch/fweikert/gap_open")
RESULTS = Path(__file__).resolve().parent / "results"

COLUMNS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits".split()
SEARCH = ["--exhaustive-search", "--alignment-type", "2", "-e", "inf", "--threads", "16",
          "--format-output", ",".join(COLUMNS)]
GAP_OPENS = [10, 11, 12, 13, 14, 16]
DETECT = 1e-3

# (family, tag, amino-acid fasta, {method: 3Di database prefix})
FAMILIES = {
    "Flaviviridae": ("flavi", ANALYSES / "phylogeny/flaviviridae/inputs/refolded_fullglyco_aa.fas", {
        "structure 3Di": "/scratch/fweikert/data/bfvd_overlap/3di/af2",
        "ESM3Di": "/scratch/fweikert/eval_suite/released/flavi",
        "ProstT5": "/scratch/fweikert/union/flavi/prostt5_db"}),
    # The ProstT5 3Di databases of the Rhabdoviridae and Picornaviridae benchmarks were removed by a scratch
    # cleanup and cannot be rebuilt here (no GPU on this node), so those two families have no ProstT5 arm.
    # The full SCOPe sweep carries ProstT5 at every gap-open instead.
    "Rhabdoviridae": ("rhabdo", VIRO / "rhabdo_aa.fasta", {
        "structure 3Di": VIRO / "rhabdo/ColabFold/db",
        "ESM3Di": VIRO / "rhabdo/ESM3Di/db"}),
    "Picornaviridae": ("picorna", VIRO / "picorna_aa.fasta", {
        "structure 3Di": VIRO / "picorna/ColabFold/db",
        "ESM3Di": VIRO / "picorna/ESM3Di/db"}),
    "Orthoherpesviridae": ("orthohe", VIRO / "orthohe_aa.fasta", {
        "structure 3Di": VIRO / "orthohe/colabfold_models/db",
        "ESM3Di": VIRO / "orthohe/ESM3Di/db",
        "ProstT5": VIRO / "orthohe/ProstT5/db"}),
}

# The proteins where ESM3Di's distant-homologue sensitivity falls far below structure-derived 3Di.
GAP_SET = {("Flaviviridae", "E0"), ("Flaviviridae", "E1"), ("Flaviviridae", "E2"),
           ("Rhabdoviridae", "M"), ("Rhabdoviridae", "P")}


def strip(name):
    return str(name).split()[0].removesuffix(".pdb")


def labels(family):
    """({id: protein}, {id: group}) for one benchmark."""
    if family == "Flaviviridae":
        lab = {strip(k): v for k, v in glycoprotein_labels(
            {p: ANALYSES / "phylogeny/flaviviridae/inputs" / f"refolded_fullglyco_{p}_aa.fas"
             for p in ("E", "E1", "E2")}).items()}
        lab = {k: v for k, v in lab.items() if v[4:6] != "UN"}
        return {k: v[:2] for k, v in lab.items()}, {k: v[:6] for k, v in lab.items()}
    selection = {"Rhabdoviridae": "selection.csv", "Picornaviridae": "selection_picornaviridae.csv",
                 "Orthoherpesviridae": "selection_orthoherpesviridae.csv"}[family]
    table = pd.read_csv(VIRO / selection)
    table = table[table["ICTV Family"] == family]
    ids = table["Viro3D ID"].astype(str)
    return dict(zip(ids, table["protein"])), dict(zip(ids, table["ICTV Genus"]))


def benchmark(family):
    """(ids, protein array, group array, {method: foldseek db path}) with one shared id set."""
    tag, aa_path, sources = FAMILIES[family]
    protein_map, group_map = labels(family)
    aa = {strip(k): v for k, v in read_fasta(aa_path)}
    three_di = {m: {strip(k): v for k, v in read_foldseek_ss(p).items()} for m, p in sources.items()}
    ids = sorted(k for k in aa if k in protein_map
                 and all(k in t and len(t[k]) == len(aa[k]) for t in three_di.values()))
    dbs = {}
    WORK.mkdir(exist_ok=True)
    for method, strings in three_di.items():
        db = WORK / f"{tag}_{method.split()[0].lower()}_db"
        if not Path(str(db) + ".dbtype").exists():
            write_foldseek_db([(k, aa[k]) for k in ids], [(k, strings[k]) for k in ids], str(db))
        dbs[method] = db
    return (ids, np.array([protein_map[k] for k in ids]), np.array([group_map[k] for k in ids]), dbs)


def search(db, gap_open, tag, method):
    """All-vs-all at one gap-open; cached on disk."""
    slug = f"{tag}_{method.split()[0].lower()}_go{gap_open}"
    tsv = WORK / f"{slug}.tsv"
    if not tsv.exists():
        subprocess.run([FOLDSEEK, "easy-search", str(db), str(db), str(tsv), str(WORK / f"tmp_{slug}")]
                       + SEARCH + ["--gap-open", f"aa:{gap_open},nucl:{gap_open}"],
                       check=True, capture_output=True)
    return tsv


def wauc(score, positive, mask):
    """Rank AUC of `score` for `positive` against `~positive`, over the pairs in `mask`."""
    w = mask.astype(float)
    u, r = np.unique(score, return_inverse=True)
    p_ = np.bincount(r, weights=w * positive, minlength=len(u))
    q_ = np.bincount(r, weights=w * ~positive, minlength=len(u))
    below = np.cumsum(q_) - q_
    return float(np.sum(p_ * (below + q_ / 2)) / (p_.sum() * q_.sum()))


def ap(score, positive, mask):
    """Average precision of `score` for `positive` against `~positive`, over the pairs in `mask`.

    Reported alongside `wauc` because ROC-AUC normalises false positives by the negative count, so it
    discounts exactly the failure this analysis is about: a penalty change that mostly removes spurious
    cross-protein hits moves the ROC curve less than it moves precision. Average precision weights the
    top of the ranking, where a user actually reads results off. One step per distinct score, so ties
    are resolved as a block rather than in the ranking's favour.
    """
    s, y = score[mask], positive[mask]
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    last = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    tp, fp = np.cumsum(y)[last], np.cumsum(~y)[last]
    prec, rec = tp / (tp + fp), tp / y.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def score(tsv, ids, protein, group):
    """Search and alignment metrics for one all-vs-all table.

    Distant homologues are the same protein in another genus; negatives are pairs of different proteins,
    as in the published family benchmarks.
    """
    n = len(ids)
    pos = {x: i for i, x in enumerate(ids)}
    t = pd.read_table(tsv, header=None, names=COLUMNS, dtype={"query": str, "target": str})
    for c in ("query", "target"):
        t[c] = t[c].map(strip)
    t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
    qi = t["query"].map(pos).to_numpy().astype(int)
    ti = t["target"].map(pos).to_numpy().astype(int)

    E = np.full((n, n), np.inf)
    F = np.full((n, n), np.nan)
    L = np.full((n, n), np.nan)
    B = np.zeros((n, n))
    E[qi, ti], F[qi, ti], L[qi, ti], B[qi, ti] = t["evalue"], t["fident"], t["alnlen"], t["bits"]

    iu = np.triu_indices(n, 1)
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (group[:, None] == group[None, :])[iu]
    distant, other, close = same_p & ~same_g, ~same_p, same_p & same_g
    best = np.isfinite(E[iu]) & (E[iu] <= np.where(np.isfinite(E.T[iu]), E.T[iu], np.inf))

    def pick(M, default=np.nan):
        """One value per unordered pair: the better-scoring direction."""
        a, b = M[iu], M.T[iu]
        v = np.where(best, a, b)
        return np.where(np.isnan(v), default, v)

    # Symmetric convention: a pair counts as detected if either search direction detects it.
    pair_e = np.minimum(np.where(np.isfinite(E[iu]), E[iu], np.inf),
                        np.where(np.isfinite(E.T[iu]), E.T[iu], np.inf))
    # The published family harness (composition_bias/mask_and_rescore.py, phylogeny/viro3d) instead takes the
    # forward direction when it is present and the reverse only otherwise. Both are reported, because the
    # symmetric one is the defensible choice and the forward one is what FINDINGS 5 and 13 quote.
    pair_e_fwd = np.where(np.isfinite(E[iu]), E[iu], E.T[iu])
    pair_f, pair_l = pick(F), pick(L)
    pair_b = np.maximum(B[iu], B.T[iu])

    # sensitivity up to the first false positive, per query (rank-based, threshold-free)
    full_d = (protein[:, None] == protein[None, :]) & (group[:, None] != group[None, :])
    full_o = protein[:, None] != protein[None, :]

    def sensitivity(pair):
        S = np.full((n, n), np.inf)
        S[iu] = pair
        S.T[iu] = pair
        return np.array([np.mean(S[i, full_d[i]] < S[i, full_o[i]].min()) if full_d[i].any() else np.nan
                         for i in range(n)])

    sens, sens_fwd = sensitivity(pair_e), sensitivity(pair_e_fwd)

    bg = pair_b[other]
    out = {
        "distant AUC (E-value)": wauc(-pair_e, distant, distant | other),
        "distant AUC (bitscore)": wauc(pair_b, distant, distant | other),
        "distant AP (E-value)": ap(-pair_e, distant, distant | other),
        "distant AP (bitscore)": ap(pair_b, distant, distant | other),
        # Recorded so the AUC/AP choice is auditable: these benchmarks score same-protein pairs against
        # cross-protein pairs within one family, so the imbalance is mild, not the 1:10^4 of a database search.
        "positive pairs": int(distant.sum()),
        "negative pairs": int(other.sum()),
        "positive rate (%)": 100 * float(distant.sum() / (distant.sum() + other.sum())),
        "sensitivity to 1st FP": float(np.nanmean(sens)),
        "sensitivity to 1st FP (published convention)": float(np.nanmean(sens_fwd)),
        "distant detected at E<1e-3 (%)": 100 * float(np.mean(pair_e[distant] < DETECT)),
        "cross-protein pairs E<1e-3": int((pair_e[other] < DETECT).sum()),
        "cross-protein pairs E<1e-3 (published convention)": int((pair_e_fwd[other] < DETECT).sum()),
        "recovered above own background p99.9 (%)":
            100 * float((pair_b[distant] > np.percentile(bg, 99.9)).mean()),
        "recovered above own background max (%)":
            100 * float((pair_b[distant] > bg.max()).mean()),
        # Foldseek writes fident to three decimals, so a median lands on that grid; the mean averages the
        # quantisation out and is the figure's quantity.
        "mean fident, distant": float(np.nanmean(pair_f[distant])),
        "mean fident, cross-protein": float(np.nanmean(pair_f[other])),
        "median fident, distant": float(np.nanmedian(pair_f[distant])),
        "median fident, same genus": float(np.nanmedian(pair_f[close])),
        "median fident, cross-protein": float(np.nanmedian(pair_f[other])),
        "median alnlen, distant": float(np.nanmedian(pair_l[distant])),
        "median alnlen, cross-protein": float(np.nanmedian(pair_l[other])),
        "mean bits, cross-protein": float(bg.mean()),
        "p99.9 bits, cross-protein": float(np.percentile(bg, 99.9)),
    }
    out["alnlen ratio, cross-protein / distant"] = (out["median alnlen, cross-protein"]
                                                    / out["median alnlen, distant"])
    per_protein = {}
    for p_ in sorted(set(protein)):
        m = distant & (protein[iu[0]] == p_)
        per_protein[p_] = {
            "sensitivity to 1st FP": float(np.nanmean(sens[protein == p_])),
            "distant AUC (E-value)": wauc(-pair_e, m, m | other) if m.any() else np.nan,
            "distant AP (E-value)": ap(-pair_e, m, m | other) if m.any() else np.nan,
            "mean fident, distant": float(np.nanmean(pair_f[m])) if m.any() else np.nan,
            "median fident, distant": float(np.nanmedian(pair_f[m])) if m.any() else np.nan,
            "median alnlen, distant": float(np.nanmedian(pair_l[m])) if m.any() else np.nan,
            "pairs": int(m.sum()),
        }
    return out, per_protein

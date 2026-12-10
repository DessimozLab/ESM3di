"""Refit the Foldseek 3Di substitution matrix for ESM3Di-predicted 3Di.

Foldseek's matrix is a log-odds matrix estimated from state correspondences in *real* structure-derived 3Di,
and it ships with the background frequencies and lambda used for E-values. ESM3Di's output has a different
state distribution, so both the matrix and its statistics are mis-specified for it.

The same estimator is applied here to ESM3Di's own output, with residue correspondences taken from the
*structure* 3Di alignments rather than from the predicted ones (which would be circular). Leave-one-family-out:
each matrix is fitted on two families and evaluated on the third.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ANALYSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
sys.path.insert(0, str(ANALYSES / "retraining_design"))
from prior_decoding import read_foldseek_ss
from evaluate_checkpoint import families

HERE = Path(__file__).resolve().parent
ALIGN = Path("/scratch/fweikert/searchable")
REFMAT = ANALYSES / "searchability/mat3di.out"
COLUMNS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits qaln taln".split()
STATES = "ACDEFGHIKLMNPQRSTVWY"
TAGS = {"Flaviviridae": "flavi", "Rhabdoviridae": "rhabdo", "Picornaviridae": "picorna"}
THREEDI = {"flavi": {"ESM3Di": "/scratch/fweikert/eval_suite/released/flavi",
                     "ColabFold": "/scratch/fweikert/data/bfvd_overlap/3di/af2"},
           "rhabdo": {"ESM3Di": "/scratch/fweikert/viro3d/rhabdo/ESM3Di/db",
                      "ColabFold": "/scratch/fweikert/viro3d/rhabdo/ColabFold/db"},
           "picorna": {"ESM3Di": "/scratch/fweikert/viro3d/picorna/ESM3Di/db",
                       "ColabFold": "/scratch/fweikert/viro3d/picorna/ColabFold/db"}}
DETECT = 1e-3
IDX = {c: i for i, c in enumerate(STATES)}


def read_matrix(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    hdr = rows[0]
    M = np.zeros((20, 20))
    for r in rows[1:]:
        if r[0] not in IDX:
            continue
        for h, v in zip(hdr, r[1:]):
            if h in IDX:
                M[IDX[r[0]], IDX[h]] = float(v)
    return M


def collect_counts(family, source):
    """Symmetric joint counts of `source` 3Di states at residue correspondences of the STRUCTURE alignment,
    over homologous pairs (same protein). Each protein class is normalised to contribute equally."""
    tag = TAGS[family]
    protein_map, group_map, _, _, _ = families()[family]
    strip = lambda s: s.removesuffix(".pdb")
    three = {strip(k): v for k, v in read_foldseek_ss(THREEDI[tag][source]).items()}
    t = pd.read_table(ALIGN / f"{tag}_ColabFold.tsv", header=None, names=COLUMNS,
                      dtype={"query": str, "target": str})
    for c in ("query", "target"):
        t[c] = t[c].str.removesuffix(".pdb")
    t = t[t["query"].isin(protein_map) & t["target"].isin(protein_map) & (t["query"] != t["target"])]
    t = t[t["query"].isin(three) & t["target"].isin(three)]
    qp, tp = t["query"].map(protein_map), t["target"].map(protein_map)
    # homologous pairs only, and only where the structural alignment is trustworthy
    keep = (qp == tp).to_numpy() & (t["evalue"] < DETECT).to_numpy()
    t = t[keep].assign(**{"class": qp.to_numpy()[keep]})

    per_class = {}
    gap = ord("-")
    for cls, d in t.groupby("class"):
        C = np.zeros((20, 20))
        for r in d.itertuples(index=False):
            q = np.frombuffer(r.qaln.encode(), np.uint8)
            u = np.frombuffer(r.taln.encode(), np.uint8)
            qi = np.cumsum(q != gap) + (r.qstart - 2)
            ti = np.cumsum(u != gap) + (r.tstart - 2)
            both = (q != gap) & (u != gap)
            qi, ti = qi[both], ti[both]
            qs, ts = three[r.query], three[r.target]
            if len(qi) == 0 or qi.max() >= len(qs) or ti.max() >= len(ts):
                continue
            a = np.frombuffer(qs.encode(), np.uint8)[qi]
            b = np.frombuffer(ts.encode(), np.uint8)[ti]
            ok = np.isin(a, [ord(c) for c in STATES]) & np.isin(b, [ord(c) for c in STATES])
            ai = np.array([IDX[chr(x)] for x in a[ok]])
            bi = np.array([IDX[chr(x)] for x in b[ok]])
            np.add.at(C, (ai, bi), 1.0)
        C = C + C.T
        if C.sum() > 0:
            per_class[cls] = C / C.sum()
    return per_class


def build_matrix(count_list):
    """BLOSUM-style half-bit log-odds from a list of per-class normalised joint count matrices."""
    q = np.mean(count_list, axis=0)
    q = q / q.sum()
    p = q.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = 2 * np.log2(q / np.outer(p, p))
    s[~np.isfinite(s)] = -10
    S = np.clip(np.rint(s), -20, 20)
    S = np.rint((S + S.T) / 2)
    return S, p, q


def solve_lambda(S, p):
    """lambda with sum_ab p(a)p(b) exp(lambda S(a,b)) = 1."""
    f = lambda lam: float((np.outer(p, p) * np.exp(lam * S)).sum()) - 1.0
    lo, hi = 1e-6, 5.0
    if f(lo) > 0:
        return float("nan")
    while f(hi) < 0 and hi < 50:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def write_matrix(path, S, p, lam, comment):
    with open(path, "w") as fh:
        fh.write(f"# {comment}\n")
        fh.write("# Background (precomputed optional): " + " ".join(f"{x:.7g}" for x in p) + "\n")
        fh.write(f"# Lambda     (precomputed optional): {lam:.6g}\n")
        fh.write("   " + "".join(f"{c:>4s}" for c in STATES + "X") + "\n")
        for i, c in enumerate(STATES):
            fh.write(f"{c}  " + "".join(f"{int(S[i, j]):4d}" for j in range(20)) + f"{0:4d}\n")
        fh.write("X  " + "".join(f"{0:4d}" for _ in range(21)) + "\n")


def main():
    (HERE / "matrices").mkdir(exist_ok=True)
    ref = read_matrix(REFMAT)
    counts = {src: {f: collect_counts(f, src) for f in TAGS} for src in ("ColabFold", "ESM3Di")}

    rows = []
    # --- validation: does the estimator reproduce Foldseek's own matrix from structure 3Di?
    allcf = [m for f in TAGS for m in counts["ColabFold"][f].values()]
    S_cf, p_cf, _ = build_matrix(allcf)
    iu = np.triu_indices(20)
    rows.append({"matrix": "estimator check: structure 3Di, all families", "fitted on": "all",
                 "Pearson vs Foldseek mat3di": float(np.corrcoef(S_cf[iu], ref[iu])[0, 1]),
                 "mean |difference|": float(np.abs(S_cf - ref)[iu].mean()),
                 "lambda": solve_lambda(S_cf, p_cf), "coil (D) self-score": S_cf[IDX["D"], IDX["D"]]})
    write_matrix(HERE / "matrices/refit_structure_all.out", S_cf, p_cf, solve_lambda(S_cf, p_cf),
                 "3Di bit/2 - re-estimated from structure 3Di (estimator validation)")

    # --- the real thing: ESM3Di matrices, leave one family out
    for held in list(TAGS) + [None]:
        src = [m for f in TAGS if f != held for m in counts["ESM3Di"][f].values()]
        S, p, _ = build_matrix(src)
        lam = solve_lambda(S, p)
        name = "pooled" if held is None else f"heldout_{TAGS[held]}"
        write_matrix(HERE / f"matrices/refit_esm3di_{name}.out", S, p, lam,
                     f"3Di bit/2 - re-estimated from ESM3Di 3Di, fitted on "
                     f"{'all three families' if held is None else 'the other two families'}")
        rows.append({"matrix": f"ESM3Di refit ({name})",
                     "fitted on": "all three" if held is None else f"not {held}",
                     "Pearson vs Foldseek mat3di": float(np.corrcoef(S[iu], ref[iu])[0, 1]),
                     "mean |difference|": float(np.abs(S - ref)[iu].mean()),
                     "lambda": lam, "coil (D) self-score": S[IDX["D"], IDX["D"]]})

    out = pd.DataFrame(rows)
    out.to_csv(HERE / "results/matrix_fits.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))
    print(f"\nFoldseek mat3di: D-D = {ref[IDX['D'], IDX['D']]:.0f}, "
          f"mean diagonal = {np.diag(ref).mean():.2f}")
    Sp = read_matrix(HERE / "matrices/refit_esm3di_pooled.out")
    print(f"ESM3Di refit   : D-D = {Sp[IDX['D'], IDX['D']]:.0f}, mean diagonal = {np.diag(Sp).mean():.2f}")


if __name__ == "__main__":
    main()

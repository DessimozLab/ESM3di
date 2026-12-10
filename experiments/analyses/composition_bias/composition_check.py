"""Steps 1-2 of the composition check: are ESM3Di's spurious cross-protein hits built out of
coil-coil alignment columns, and how do the predicted 3Di strings differ from the reference?"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

ANALYSES = Path("/users/fweikert/ESM3di/experiments/analyses")
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
sys.path.insert(0, str(ANALYSES / "retraining_design"))
from prior_decoding import read_foldseek_ss
from evaluate_checkpoint import families

ALIGN = Path("/scratch/fweikert/searchable")
OUT = Path(__file__).resolve().parent
COLUMNS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits qaln taln".split()
DETECT = 1e-3
STATES = "ACDEFGHIKLMNPQRSTVWYX"
RNG = np.random.default_rng(0)
BACKGROUND = 20000

# --- 3Di substitution matrix ------------------------------------------------------------------
rows = [l.split() for l in open(ANALYSES / "searchability/mat3di.out") if l.strip() and not l.startswith("#")]
hdr = rows[0]
MAT = np.zeros((128, 128), dtype=np.int16)
for r in rows[1:]:
    for h, v in zip(hdr, r[1:]):
        MAT[ord(r[0]), ord(h)] = int(v)
DD = MAT[ord("D"), ord("D")]

# --- 3Di string composition -------------------------------------------------------------------
def run_lengths(s, ch="D"):
    a = np.frombuffer(s.encode(), np.uint8) == ord(ch)
    if not a.any():
        return 0, 0.0
    d = np.diff(np.concatenate(([0], a.view(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    L = ends - starts
    return int(L.max()), float(L[L >= 5].sum() / len(a))

def window_entropy(s, w=20):
    a = np.frombuffer(s.encode(), np.uint8)
    if len(a) < w:
        w = len(a)
    ent = []
    for i in range(0, len(a) - w + 1, 5):
        _, c = np.unique(a[i:i + w], return_counts=True)
        p = c / c.sum()
        ent.append(-(p * np.log2(p)).sum())
    return float(np.mean(ent)) if ent else np.nan

def composition(threedi, protein):
    out = []
    for k, s in threedi.items():
        if k not in protein:
            continue
        a = np.frombuffer(s.encode(), np.uint8)
        _, c = np.unique(a, return_counts=True)
        p = c / c.sum()
        mx, frac5 = run_lengths(s)
        out.append({"id": k, "protein": protein[k], "length": len(s),
                    "coil fraction": float((a == ord("D")).mean()),
                    "entropy (bits)": float(-(p * np.log2(p)).sum()),
                    "window entropy (w=20)": window_entropy(s),
                    "longest coil run": mx, "residues in coil runs >=5": frac5})
    return pd.DataFrame(out)

# --- per-alignment column statistics ----------------------------------------------------------
def aln_stats(qaln, taln, qstart, tstart, q3di, t3di):
    q = np.frombuffer(qaln.encode(), np.uint8)
    t = np.frombuffer(taln.encode(), np.uint8)
    gap = ord("-")
    qi = np.cumsum(q != gap) + (qstart - 2)
    ti = np.cumsum(t != gap) + (tstart - 2)
    both = (q != gap) & (t != gap)
    qi, ti = qi[both], ti[both]
    if len(qi) == 0 or qi.max() >= len(q3di) or ti.max() >= len(t3di):
        return None
    qs = np.frombuffer(q3di.encode(), np.uint8)[qi]
    ts = np.frombuffer(t3di.encode(), np.uint8)[ti]
    score = MAT[qs, ts]
    dd = (qs == ord("D")) & (ts == ord("D"))
    pos = score > 0
    total_pos = score[pos].sum()
    return {"columns": len(qi),
            "3Di score": int(score.sum()),
            "3Di score per column": float(score.mean()),
            "coil-coil columns": float(dd.mean()),
            "either coil": float(((qs == ord("D")) | (ts == ord("D"))).mean()),
            "score share from coil-coil": float(score[dd].sum() / total_pos) if total_pos > 0 else np.nan,
            "identical state columns": float((qs == ts).mean())}

# --- main -------------------------------------------------------------------------------------
FAM = families()
TAGS = {"Flaviviridae": "flavi", "Rhabdoviridae": "rhabdo", "Picornaviridae": "picorna"}
THREEDI = {"Flaviviridae": {"ESM3Di": "/scratch/fweikert/eval_suite/released/flavi",
                            "ColabFold": "/scratch/fweikert/data/bfvd_overlap/3di/af2"},
           "Rhabdoviridae": {"ESM3Di": "/scratch/fweikert/viro3d/rhabdo/ESM3Di/db",
                             "ColabFold": "/scratch/fweikert/viro3d/rhabdo/ColabFold/db"},
           "Picornaviridae": {"ESM3Di": "/scratch/fweikert/viro3d/picorna/ESM3Di/db",
                              "ColabFold": "/scratch/fweikert/viro3d/picorna/ColabFold/db"}}

hits_all, comp_all = [], []
for family, tag in TAGS.items():
    protein, group, _, _, _ = FAM[family]
    for method, prefix in THREEDI[family].items():
        threedi = read_foldseek_ss(prefix)
        comp = composition(threedi, protein)
        comp["family"], comp["method"] = family, method
        comp_all.append(comp)

        t = pd.read_table(ALIGN / f"{tag}_{method}.tsv", header=None, names=COLUMNS,
                          dtype={"query": str, "target": str})
        for c in ("query", "target"):
            t[c] = t[c].str.removesuffix(".pdb")
        t = t[t["query"].isin(protein) & t["target"].isin(protein) & (t["query"] != t["target"])]
        t = t[t["query"].isin(threedi) & t["target"].isin(threedi)]
        qp, tp = t["query"].map(protein), t["target"].map(protein)
        qg, tg = t["query"].map(group), t["target"].map(group)
        same_p = (qp == tp).to_numpy()
        sig = (t["evalue"] < DETECT).to_numpy()
        kind = np.where(~same_p, "different protein", np.where((qg != tg).to_numpy(), "distant homologue", "same group"))
        label = np.where(~same_p & sig, "false positive",
                 np.where((kind == "distant homologue") & sig, "detected homologue",
                 np.where(~same_p & ~sig, "different protein, not significant", "other")))
        t = t.assign(**{"query protein": qp.to_numpy(), "target protein": tp.to_numpy(), "class": label})

        keep = t["class"].isin(["false positive", "detected homologue"]).to_numpy()
        bg = np.flatnonzero((t["class"] == "different protein, not significant").to_numpy())
        if len(bg) > BACKGROUND:
            bg = RNG.choice(bg, BACKGROUND, replace=False)
        idx = np.union1d(np.flatnonzero(keep), bg)
        sub = t.iloc[idx]

        recs = []
        for r in sub.itertuples(index=False):
            s = aln_stats(r.qaln, r.taln, r.qstart, r.tstart, threedi[r.query], threedi[r.target])
            if s is None:
                continue
            s.update({"family": family, "method": method, "query": r.query, "target": r.target,
                      "query protein": getattr(r, "_14"), "target protein": getattr(r, "_15"),
                      "class": r[-1], "evalue": r.evalue, "bits": r.bits, "fident": r.fident,
                      "alnlen": r.alnlen})
            recs.append(s)
        h = pd.DataFrame(recs)
        hits_all.append(h)
        print(f"{family:16s} {method:10s} alignments scored {len(h):6d} "
              f"(FP {int((h['class']=='false positive').sum()):4d}, "
              f"detected {int((h['class']=='detected homologue').sum()):6d})", flush=True)

hits = pd.concat(hits_all, ignore_index=True)
comp = pd.concat(comp_all, ignore_index=True)
hits.to_csv(OUT / "alignment_stats.csv.gz", index=False)
comp.to_csv(OUT / "threedi_composition.csv.gz", index=False)
print(f"\nDD score = {DD}; wrote {len(hits)} alignments, {len(comp)} proteins")

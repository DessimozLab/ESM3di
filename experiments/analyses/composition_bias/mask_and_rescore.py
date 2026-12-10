"""Steps 3-4: mask low-complexity stretches of the predicted 3Di, re-run the all-vs-all searches,
and measure both the false positives and the distant-homologue sensitivity."""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ANALYSES = Path("/users/fweikert/ESM3di/experiments/analyses")
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
sys.path.insert(0, str(ANALYSES / "retraining_design"))
from prior_decoding import read_foldseek_ss, read_fasta
from evaluate_checkpoint import families
from esm3di.inference.foldseek_db import write_foldseek_db

FOLDSEEK = "/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/866b21b8980960999ad4b71443d8f6bd_/bin/foldseek"
WORK = Path("/scratch/fweikert/composition"); WORK.mkdir(exist_ok=True)
OUT = Path(__file__).resolve().parent
COLUMNS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits".split()
SEARCH = ["--threads", "14", "--exhaustive-search", "--alignment-type", "2", "-e", "inf",
          "--format-output", ",".join(COLUMNS)]
DETECT = 1e-3
AA = {"flavi": [ANALYSES / "phylogeny/flaviviridae/inputs/refolded_fullglyco_aa.fas"],
      "rhabdo": [Path("/scratch/fweikert/viro3d/rhabdo_aa.fasta")],
      "picorna": [Path("/scratch/fweikert/viro3d/picorna_aa.fasta")]}
ESM = {"flavi": "/scratch/fweikert/eval_suite/released/flavi",
       "rhabdo": "/scratch/fweikert/viro3d/rhabdo/ESM3Di/db",
       "picorna": "/scratch/fweikert/viro3d/picorna/ESM3Di/db"}
TAGS = {"Flaviviridae": "flavi", "Rhabdoviridae": "rhabdo", "Picornaviridae": "picorna"}


# --- masks ------------------------------------------------------------------------------------
def mask_runs(s, minlen):
    a = np.frombuffer(s.encode(), np.uint8).copy()
    same = np.concatenate(([False], a[1:] == a[:-1]))
    d = np.diff(np.concatenate(([0], (~same).astype(np.int8))))
    starts = np.flatnonzero(np.concatenate(([True], ~same)))
    ends = np.append(starts[1:], len(a))
    for st, en in zip(starts, ends):
        if en - st >= minlen:
            a[st:en] = ord("X")
    return a.tobytes().decode()


def mask_entropy(s, w=12, thresh=1.2):
    a = np.frombuffer(s.encode(), np.uint8).copy()
    n = len(a)
    if n < w:
        return s
    keep = np.ones(n, bool)
    for i in range(n - w + 1):
        _, c = np.unique(a[i:i + w], return_counts=True)
        p = c / c.sum()
        if -(p * np.log2(p)).sum() < thresh:
            keep[i:i + w] = False
    a[~keep] = ord("X")
    return a.tobytes().decode()


VARIANTS = {"baseline": lambda s: s,
            "mask runs >=5": lambda s: mask_runs(s, 5),
            "mask runs >=8": lambda s: mask_runs(s, 8),
            "mask low entropy (w=12, <1.2 bits)": mask_entropy}


# --- scoring, exactly as the benchmark --------------------------------------------------------
def wauc(score, positive, mask):
    w = mask.astype(float)
    u, r = np.unique(score, return_inverse=True)
    p_ = np.bincount(r, weights=w * positive, minlength=len(u))
    q_ = np.bincount(r, weights=w * ~positive, minlength=len(u))
    below = np.cumsum(q_) - q_
    return float(np.sum(p_ * (below + q_ / 2)) / (p_.sum() * q_.sum()))


def score_search(tsv, ids, protein, group):
    n = len(ids)
    pos = {x: i for i, x in enumerate(ids)}
    t = pd.read_table(tsv, header=None, names=COLUMNS, dtype={"query": str, "target": str})
    for c in ("query", "target"):
        t[c] = t[c].str.removesuffix(".pdb")
    t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
    E = np.full((n, n), np.inf)
    E[t["query"].map(pos).to_numpy().astype(int), t["target"].map(pos).to_numpy().astype(int)] = t["evalue"].to_numpy()
    iu = np.triu_indices(n, 1)
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (group[:, None] == group[None, :])[iu]
    distant, other = same_p & ~same_g, ~same_p
    pair_e = np.where(np.isfinite(E[iu]), E[iu], E.T[iu])

    S = np.full((n, n), np.inf)
    S[iu] = pair_e; S.T[iu] = pair_e
    full_d = (protein[:, None] == protein[None, :]) & (group[:, None] != group[None, :])
    full_o = protein[:, None] != protein[None, :]
    sens = np.array([np.mean(S[i, full_d[i]] < S[i, full_o[i]].min()) if full_d[i].any() else np.nan
                     for i in range(n)])
    per_protein = {p_: float(np.nanmean(sens[protein == p_])) for p_ in sorted(set(protein))}
    return {"distant AUC": wauc(-pair_e, distant, distant | other),
            "sensitivity to 1st FP": float(np.nanmean(sens)),
            "distant detected (%)": 100 * float(np.mean(pair_e[distant] < DETECT)),
            "other-protein pairs E<1e-3": int((pair_e[other] < DETECT).sum())}, per_protein


# --- run --------------------------------------------------------------------------------------
FAM = families()
summary, protein_rows, maskamt = [], [], []
for family, tag in TAGS.items():
    protein_map, group_map, _, _, _ = FAM[family]
    threedi = {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss(ESM[tag]).items()}
    aa = {}
    for p in AA[tag]:
        aa.update({k.split()[0].removesuffix(".pdb"): v for k, v in read_fasta(p)})
    ids = sorted(k for k in threedi if k in protein_map and k in aa and len(aa[k]) == len(threedi[k]))
    protein = np.array([protein_map[k] for k in ids])
    group = np.array([group_map[k] for k in ids])
    print(f"\n{family}: {len(ids)} proteins", flush=True)

    for vname, fn in VARIANTS.items():
        masked = {k: fn(threedi[k]) for k in ids}
        frac = float(np.mean([sum(c == "X" for c in masked[k]) / len(masked[k]) for k in ids]))
        maskamt.append({"family": family, "variant": vname, "masked residue fraction": frac})
        slug = vname.replace(" ", "_").replace(">=", "ge").replace("(", "").replace(")", "").replace(",", "").replace("<", "lt").replace(".", "")
        db = WORK / f"{tag}_{slug}"
        tsv = WORK / f"{tag}_{slug}.tsv"
        if not tsv.exists():
            write_foldseek_db([(k, aa[k]) for k in ids], [(k, masked[k]) for k in ids], str(db))
            subprocess.run([FOLDSEEK, "easy-search", str(db), str(db), str(tsv), str(WORK / f"tmp_{slug}_{tag}")]
                           + SEARCH, check=True, capture_output=True)
        main, per_p = score_search(tsv, ids, protein, group)
        main.update({"family": family, "variant": vname, "masked residue fraction": frac})
        summary.append(main)
        for p_, v in per_p.items():
            protein_rows.append({"family": family, "variant": vname, "protein": p_, "sensitivity to 1st FP": v})
        print(f"  {vname:38s} masked {frac:5.1%}  AUC {main['distant AUC']:.3f}  "
              f"sens {main['sensitivity to 1st FP']:.3f}  FP {main['other-protein pairs E<1e-3']:4d}", flush=True)

pd.DataFrame(summary).to_csv(OUT / "masking_summary.csv", index=False)
pd.DataFrame(protein_rows).to_csv(OUT / "masking_per_protein.csv", index=False)
print("\nwritten")

"""Run the retraining evaluation suite (EVALUATION.md) on any ESM3Di checkpoint.

    python evaluate_checkpoint.py --name released
    python evaluate_checkpoint.py --name mlm_fixed --checkpoint /path/to/epoch_5.pt

Emits, under results/<name>/:
    tier_a.csv   per-protein sensitivity to the first false positive and AUC, with the structure-3Di and
                 jackhmmer reference lines and the gap; plus the gap-set / guard-set / control-set summary
    tier_b.csv   per-protein alignment recovery (the tracking metric)
    tier_c.csv   diagnostics: identity, coil over-prediction, rank of the true state, homologue consistency
    summary.json the success-bar verdict and provenance (checkpoint hash, code hash)

Environment: use /users/fweikert/miniforge3/envs/esm3di/bin/python. The scratch env
/scratch/fweikert/envs/esm3di-test is damaged (its standard library is incomplete) and must not be used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSES = HERE.parent
REPO = ANALYSES.parents[1]
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
from prior_decoding import cache_probabilities, decode, read_foldseek_ss, write_fasta  # noqa: E402
from monophyly import glycoprotein_labels  # noqa: E402

from esm3di.inference.foldseek_db import write_foldseek_db  # noqa: E402

WORK = Path("/scratch/fweikert/eval_suite")
VIRO = Path("/scratch/fweikert/viro3d")
ALIGN = Path("/scratch/fweikert/searchable")          # cached reference alignments
FOLDSEEK = "/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/866b21b8980960999ad4b71443d8f6bd_/bin/foldseek"
COLUMNS = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits qaln taln".split()
SEARCH = ["--threads", "16", "--exhaustive-search", "--alignment-type", "2", "-e", "inf",
          "--format-output", ",".join(COLUMNS)]
DETECTION_EVALUE = 1e-3
strip = lambda s: s.removesuffix(".pdb")

# EVALUATION.md: the three roles a protein can play
GAP_SET = [("Flaviviridae", "E0"), ("Flaviviridae", "E1"), ("Flaviviridae", "E2"),
           ("Rhabdoviridae", "M"), ("Rhabdoviridae", "P")]
GUARD_SET = [("Rhabdoviridae", "N"), ("Rhabdoviridae", "G"), ("Picornaviridae", "VP1"),
             ("Picornaviridae", "2C"), ("Picornaviridae", "3C"), ("Picornaviridae", "3D")]
CONTROL_SET = [("Picornaviridae", "2B"), ("Picornaviridae", "3A")]
BAR_CONTINUE, BAR_APPLICATION = 0.50, 0.626


# ---------------------------------------------------------------------------------------------------------
# benchmark definitions
# ---------------------------------------------------------------------------------------------------------

def families():
    """{family: (aa records, {id: protein}, {id: group}, reference 3Di db, alignment tag)}."""
    labels = {strip(k): v for k, v in glycoprotein_labels(
        {p: ANALYSES / "phylogeny/flaviviridae/inputs" / f"refolded_fullglyco_{p}_aa.fas"
         for p in ("E", "E1", "E2")}).items()}
    labels = {k: v for k, v in labels.items() if v[4:6] != "UN"}
    out = {"Flaviviridae": ({k: v[:2] for k, v in labels.items()}, {k: v[:6] for k, v in labels.items()},
                            Path("/scratch/fweikert/data/bfvd_overlap/3di/af2"), "flavi", None)}
    for family, selection, tag in (("Rhabdoviridae", "selection.csv", "rhabdo"),
                                   ("Picornaviridae", "selection_picornaviridae.csv", "picorna")):
        table = pd.read_csv(VIRO / selection)
        table = table[table["ICTV Family"] == family]
        out[family] = (dict(zip(table["Viro3D ID"], table["protein"])),
                       dict(zip(table["Viro3D ID"], table["ICTV Genus"])),
                       VIRO / f"{tag}/ColabFold/db", tag, VIRO / "pdb")
    return out


def amino_acids(prefix):
    """{name: sequence} of a Foldseek database."""
    names = dict(line.split("\t")[:2] for line in open(f"{prefix}.lookup"))
    data = Path(str(prefix)).read_bytes()
    out = {}
    for line in open(f"{prefix}.index"):
        key, offset, length = line.split()[:3]
        out[strip(names[key])] = data[int(offset):int(offset) + int(length)].rstrip(b"\x00\n").decode()
    return out


def reference_lines():
    """Per-protein sensitivity of structure 3Di and jackhmmer, from the existing benchmark tables."""
    base = pd.read_csv(ANALYSES / "profile_search/results/sequence_profile_baselines_by_protein.csv")
    base = base[base["method"].isin(["structure 3Di (AlphaFold2)", "structure 3Di (ColabFold)", "jackhmmer"])].copy()
    base["method"] = base["method"].str.replace(r"structure 3Di.*", "structure", regex=True)
    ref = base.pivot_table(index=["benchmark", "protein"], columns="method",
                           values="sensitivity to 1st FP").reset_index().rename(columns={"benchmark": "family"})
    picorna = pd.read_csv(ANALYSES / "phylogeny/viro3d/results/picornaviridae_by_protein.csv")
    picorna = picorna[picorna["method"] == "ColabFold"][["protein", "sensitivity to 1st FP"]]
    picorna = picorna.rename(columns={"sensitivity to 1st FP": "structure"}).assign(family="Picornaviridae",
                                                                                   jackhmmer=np.nan)
    return pd.concat([ref, picorna], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------

def read_search(path):
    hits = pd.read_table(path, header=None, names=COLUMNS, dtype={"query": str, "target": str})
    hits["query"] = hits["query"].map(strip)
    hits["target"] = hits["target"].map(strip)
    return hits[hits["query"] != hits["target"]]


def alignment_map(qaln, taln, qstart, tstart, limit=4096):
    q = np.frombuffer(qaln.encode(), np.uint8)
    t = np.frombuffer(taln.encode(), np.uint8)
    gap = ord("-")
    qi = np.cumsum(q != gap) + (qstart - 2)
    ti = np.cumsum(t != gap) + (tstart - 2)
    both = (q != gap) & (t != gap)
    return np.sort(qi[both].astype(np.int64) * limit + ti[both])


def pair_evalues(hits, ids):
    """Symmetric E-value matrix; a pair without an alignment counts as unrelated.

    Convention of the benchmark notebooks, which must be matched exactly or the candidate is scored on a more
    favourable rule than the structure-3Di and jackhmmer reference lines it is compared against: for each
    unordered pair take the hit of the alphabetically first sequence against the second, falling back to the
    reverse hit. NOT the better of the two directions, which inflates every sensitivity (mean +0.007 here).
    """
    pos = {x: i for i, x in enumerate(ids)}           # ids are sorted, so index order is alphabetical
    hits = hits[hits["query"].isin(pos) & hits["target"].isin(pos)]
    n = len(ids)
    directed = np.full((n, n), np.inf)
    directed[hits["query"].map(pos).to_numpy(), hits["target"].map(pos).to_numpy()] = hits["evalue"].to_numpy()
    upper = np.triu_indices(n, 1)
    forward = directed[upper]
    value = np.where(np.isfinite(forward), forward, directed[upper[1], upper[0]])
    E = np.full((n, n), np.inf)
    E[upper[0], upper[1]] = value
    E[upper[1], upper[0]] = value
    return E


def sensitivity_and_auc(E, protein, group):
    """Per query: sensitivity up to the first other-protein hit, and AUC of distant pairs against them."""
    n = len(protein)
    distant = (protein[:, None] == protein[None, :]) & (group[:, None] != group[None, :])
    other = protein[:, None] != protein[None, :]
    sens, auc = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(n):
        if not distant[i].any() or not other[i].any():
            continue
        a, b = E[i, distant[i]], np.sort(E[i, other[i]])
        sens[i] = np.mean(a < b[0])
        above = np.searchsorted(b, a, side="left")
        ties = np.searchsorted(b, a, side="right") - above
        auc[i] = np.mean((above + 0.5 * ties) / len(b))
    return sens, auc


def recovery(reference_alignments, predicted_alignments, pairs, protein):
    out = []
    for pair in pairs:
        r = reference_alignments.get(pair)
        if r is None or len(r) == 0:
            continue
        e = predicted_alignments.get(pair, np.array([], np.int64))
        out.append({"protein": protein[pair[0]],
                    "alignment recovery": len(np.intersect1d(r, e, assume_unique=True)) / len(r)})
    return pd.DataFrame(out).groupby("protein")["alignment recovery"].mean()


def load_reference_alignments(tag, pairs):
    out = {}
    for chunk in pd.read_table(ALIGN / f"{tag}_ColabFold.tsv", header=None, names=COLUMNS,
                               dtype={"query": str, "target": str}, chunksize=200_000):
        chunk["query"] = chunk["query"].map(strip)
        chunk["target"] = chunk["target"].map(strip)
        for hit in chunk[[(q, t) in pairs for q, t in zip(chunk["query"], chunk["target"])]].itertuples(index=False):
            out[(hit.query, hit.target)] = alignment_map(hit.qaln, hit.taln, hit.qstart, hit.tstart)
    return out


def ca_plddt(path):
    return np.array([float(l[60:66]) for l in open(path) if l.startswith("ATOM") and l[12:16].strip() == "CA"])


# ---------------------------------------------------------------------------------------------------------

def evaluate(name, checkpoint):
    run = WORK / name
    run.mkdir(parents=True, exist_ok=True)
    results = HERE / "results" / name
    results.mkdir(parents=True, exist_ok=True)
    tier_a, tier_b, tier_c = [], [], []

    for family, (protein_of, group_of, ref_db, tag, pdb_dir) in families().items():
        ids = sorted(protein_of)
        aa = amino_acids(ref_db)
        records = [(i, aa[i]) for i in ids]
        reference = {strip(k): v for k, v in read_foldseek_ss(ref_db).items()}

        probabilities = cache_probabilities(records, run / f"{tag}_probabilities.npz", model=checkpoint)
        predicted = decode(probabilities, 0.0)

        out = run / f"{tag}_allvall.tsv"
        if not out.exists():
            write_foldseek_db(records, [(i, predicted[i]) for i in ids], str(run / tag))
            subprocess.run([FOLDSEEK, "easy-search", str(run / tag), str(run / tag), str(out),
                            str(run / f"tmp_{tag}"), *SEARCH], check=True, capture_output=True)
        hits = read_search(out)

        protein = np.array([protein_of[i] for i in ids])
        group = np.array([group_of[i] for i in ids])
        sens, auc = sensitivity_and_auc(pair_evalues(hits, ids), protein, group)
        block = pd.DataFrame({"family": family, "protein": protein, "sensitivity": sens, "AUC": auc})
        tier_a.append(block.groupby(["family", "protein"]).mean().reset_index())

        # Tier B: alignment recovery against the structure-3Di alignment
        pairs = {(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]
                 if protein_of[a] == protein_of[b] and group_of[a] != group_of[b]}
        ref_aln = load_reference_alignments(tag, pairs)
        pred_aln = {}
        for hit in hits[[(q, t) in pairs for q, t in zip(hits["query"], hits["target"])]].itertuples(index=False):
            pred_aln[(hit.query, hit.target)] = alignment_map(hit.qaln, hit.taln, hit.qstart, hit.tstart)
        rec = recovery(ref_aln, pred_aln, pairs, protein_of).rename("alignment recovery").reset_index()
        tier_b.append(rec.assign(family=family))

        # Tier C: diagnostics on confidently predicted reference residues
        rows = []
        for i in ids:
            a = np.frombuffer(reference[i].encode(), np.uint8)
            b = np.frombuffer(predicted[i].encode(), np.uint8)
            if len(a) != len(b):
                continue
            mask = np.ones(len(a), bool)
            if pdb_dir is not None and (pdb_dir / f"{i}.pdb").exists():
                pl = ca_plddt(pdb_dir / f"{i}.pdb")
                if len(pl) == len(a):
                    mask = pl >= 70
            if not mask.any():
                continue
            p = probabilities[i][mask]
            order = np.argsort(-p, axis=1)
            true = np.array([ord(c) for c in reference[i]])[mask]
            states = np.array([ord(c) for c in "ACDEFGHIKLMNPQRSTVWY"])
            true_index = np.searchsorted(states, true)
            rank = np.argmax(order == true_index[:, None], axis=1)
            rows.append({"protein": protein_of[i], "identity": (a == b).mean(),
                         "identity (confident)": (a[mask] == b[mask]).mean(),
                         "reference coil": int((a[mask] == ord("D")).sum()),
                         "predicted coil": int((b[mask] == ord("D")).sum()),
                         "confident residues": int(mask.sum()),
                         "top-1 (confident)": (rank == 0).mean(), "top-3 (confident)": (rank < 3).mean()})
        # the coil ratio is pooled over the class; averaging per-protein ratios explodes when a protein has
        # no coil residues among its confident ones (picornavirus 2B and 3A)
        agg = pd.DataFrame(rows).groupby("protein").agg(
            **{"identity": ("identity", "mean"), "identity (confident)": ("identity (confident)", "mean"),
               "top-1 (confident)": ("top-1 (confident)", "mean"), "top-3 (confident)": ("top-3 (confident)", "mean"),
               "reference coil": ("reference coil", "sum"), "predicted coil": ("predicted coil", "sum"),
               "confident residues": ("confident residues", "sum")}).reset_index()
        agg["reference coil share"] = agg["reference coil"] / agg["confident residues"]
        agg["predicted coil share"] = agg["predicted coil"] / agg["confident residues"]
        agg["coil ratio"] = np.where(agg["reference coil"] > 0,
                                     agg["predicted coil"] / agg["reference coil"].clip(lower=1), np.nan)
        tier_c.append(agg.assign(family=family))

    a = pd.concat(tier_a).merge(reference_lines(), on=["family", "protein"], how="left")
    a["gap"] = a["structure"] - a["sensitivity"]
    b = pd.concat(tier_b)[["family", "protein", "alignment recovery"]]
    c = pd.concat(tier_c)
    a = a.merge(b, on=["family", "protein"]).merge(c, on=["family", "protein"])

    def mean_over(pairs):
        sel = a.set_index(["family", "protein"]).reindex(pairs)
        return float(sel["sensitivity"].mean())

    verdict = {"name": name, "checkpoint": str(checkpoint or "released (default HF repo)"),
               "gap set mean sensitivity": mean_over(GAP_SET),
               "guard set min sensitivity": float(a.set_index(["family", "protein"]).reindex(GUARD_SET)["sensitivity"].min()),
               "control set mean sensitivity": mean_over(CONTROL_SET),
               "bar: worth continuing (>=0.50)": mean_over(GAP_SET) >= BAR_CONTINUE,
               "bar: beats profile search (>=0.626)": mean_over(GAP_SET) >= BAR_APPLICATION,
               "regression guard (all guard-set >=0.95)": bool(
                   a.set_index(["family", "protein"]).reindex(GUARD_SET)["sensitivity"].min() >= 0.95),
               "code sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]}
    a.round(4).to_csv(results / "tier_a.csv", index=False)
    b.round(4).to_csv(results / "tier_b.csv", index=False)
    c.round(4).to_csv(results / "tier_c.csv", index=False)
    (results / "summary.json").write_text(json.dumps(verdict, indent=2))
    pd.set_option("display.width", 220)
    print(a[["family", "protein", "sensitivity", "structure", "gap", "jackhmmer",
             "alignment recovery", "identity (confident)", "coil ratio", "top-3 (confident)"]]
          .sort_values("gap", ascending=False).round(3).to_string(index=False))
    print("\n" + json.dumps(verdict, indent=2))
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--checkpoint", default=None, help="local .pt or HF repo; default = released model")
    evaluate(**vars(parser.parse_args()))

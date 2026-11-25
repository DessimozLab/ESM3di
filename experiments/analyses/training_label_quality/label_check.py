"""Do ESM3Di's training labels for the Flaviviridae glycoproteins agree with the mature-protein structures?

For each of the 626 E/E1/E2 glycoproteins of `phylogeny/flaviviridae` every residue is mapped to its
closest BFVD v2 entry (MMseqs2, the training set of the released model) and three 3Di strings are compared
position by position:

    label  - BFVD v2 3Di of the aligned residue (what the model was trained on), with its BFVD pLDDT
    AF2    - 3Di of the AlphaFold2 model of the mature glycoprotein (the benchmark reference)
    ESM3Di - the released model's prediction

The training loss ignores residues with BFVD pLDDT < 50 and weights 50-60 by 0.4 and >= 60 by 0.9
(`training/src/esm3di_training/losses.py`), so labels are reported by those bins.

Per sequence, the agreement of the labels with AF2 is then compared with how much worse ESM3Di detects
distant homologues than AF2 3Di in the all-vs-all searches of `flaviviridae_group_auc.ipynb`.

Inputs (not tracked) are under /scratch; see README.md for how they were made.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "experiments" / "analyses" / "phylogeny" / "shared"))
from monophyly import glycoprotein_labels  # noqa: E402

FA = REPO / "experiments" / "analyses" / "phylogeny" / "flaviviridae" / "inputs"
OVERLAP = Path("/scratch/fweikert/data/bfvd_overlap")
WORK = Path("/scratch/fweikert/label_check")
SEARCHES = Path("/scratch/fweikert/phylogeny/flaviviridae")
RESULTS = HERE / "results"

PLDDT_BINS = [0, 50, 60, 70, 90, 101]
PLDDT_LABELS = ["<50 (ignored)", "50-60 (w 0.4)", "60-70", "70-90", ">=90"]
IDENTITY_BINS = [0, 0.5, 0.9, 0.98, 1.01]
IDENTITY_LABELS = ["<50%", "50-90%", "90-98%", ">=98%"]
COLUMNS = ["query", "target", "fident", "alnlen", "mismatch", "gapopen", "qstart", "qend",
           "tstart", "tend", "evalue", "bits"]


def strip(name):
    return name.removesuffix(".pdb")


def read_ss(prefix):
    names = dict(line.split("\t")[:2] for line in open(f"{prefix}.lookup"))
    data = Path(f"{prefix}_ss").read_bytes()
    out = {}
    for line in open(f"{prefix}_ss.index"):
        key, offset, length = line.split()[:3]
        out[strip(names[key])] = data[int(offset):int(offset) + int(length)].rstrip(b"\x00\n").decode().upper()
    return out


def read_fasta(path):
    out, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = strip(line[1:].split()[0])
            out[name] = []
        elif line:
            out[name].append(line.upper())
    return {k: "".join(v) for k, v in out.items()}


def ca_plddt_cif(path):
    """Per-residue pLDDT (B factor of CA) from a BFVD mmCIF."""
    header, values = [], []
    for line in open(path):
        if line.startswith("_atom_site."):
            header.append(line.strip().split(".", 1)[1])
        elif line.startswith("ATOM"):
            fields = line.split()
            if fields[header.index("label_atom_id")] == "CA":
                values.append(float(fields[header.index("B_iso_or_equiv")]))
    return np.array(values)


def ca_plddt_pdb(path):
    return np.array([float(line[60:66]) for line in open(path)
                     if line.startswith("ATOM") and line[12:16].strip() == "CA"])


def residue_table(queries, af2, esm, labels_3di, alignments):
    """One row per glycoprotein residue with its closest BFVD label (or none)."""
    plddt_cache = {}
    rows = []
    best = {}  # (query, position) -> (fident, bits, label, plddt, target)
    for hit in alignments.itertuples(index=False):
        if hit.target not in plddt_cache:
            plddt_cache[hit.target] = ca_plddt_cif(WORK / "cif" / f"{hit.target}.cif")
        plddt, ss = plddt_cache[hit.target], labels_3di[hit.target]
        assert len(plddt) == len(ss) == hit.tlen, hit.target
        qpos, tpos = hit.qstart - 1, hit.tstart - 1
        for qa, ta in zip(hit.qaln, hit.taln):
            if qa != "-" and ta != "-":
                key = (hit.query, qpos)
                if key not in best or (hit.fident, hit.bits) > best[key][:2]:
                    best[key] = (hit.fident, hit.bits, ss[tpos], plddt[tpos], hit.target, qa == ta)
            qpos += qa != "-"
            tpos += ta != "-"
    for name in queries:
        ref, pred = af2[name], esm[name]
        assert len(ref) == len(pred), name
        ref_plddt = ca_plddt_pdb(PDBS[name])
        assert len(ref_plddt) == len(ref), name
        for i, (a, e) in enumerate(zip(ref, pred)):
            fident, _, label, plddt, target, same_aa = best.get((name, i), (np.nan, 0, None, np.nan, None, False))
            rows.append((name, i, a, e, label, plddt, fident, target, same_aa, ref_plddt[i]))
    table = pd.DataFrame(rows, columns=["sequence", "position", "af2", "esm3di", "label", "label_plddt",
                                        "hit_identity", "bfvd_entry", "same_residue", "af2_plddt"])
    table["has_label"] = table["label"].notna()
    table["plddt_bin"] = pd.cut(table["label_plddt"], PLDDT_BINS, right=False, labels=PLDDT_LABELS)
    table["identity_bin"] = pd.cut(table["hit_identity"], IDENTITY_BINS, right=False, labels=IDENTITY_LABELS)
    table["label_vs_af2"] = table["label"] == table["af2"]
    table["esm_vs_label"] = table["esm3di"] == table["label"]
    table["esm_vs_af2"] = table["esm3di"] == table["af2"]
    return table


def agreement_summary(table, by):
    labelled = table[table["has_label"]]
    out = labelled.groupby(by, observed=True).agg(
        residues=("position", "size"),
        label_vs_af2=("label_vs_af2", "mean"),
        esm3di_vs_label=("esm_vs_label", "mean"),
        esm3di_vs_af2=("esm_vs_af2", "mean"),
    )
    out["share_of_residues"] = out["residues"] / len(table)
    return out


def per_query_auc(method, groups):
    """Per sequence: AUC of distant homologues (same protein, other group) vs other proteins, by E-value."""
    hits = pd.read_table(SEARCHES / f"{method}_fullglyco" / "allvall_1.csv", header=None, names=COLUMNS)
    for column in ("query", "target"):
        hits[column] = hits[column].map(strip)
    hits = hits[hits["query"].isin(groups) & hits["target"].isin(groups) & (hits["query"] != hits["target"])]
    hits = hits[[groups[q] != groups[t] for q, t in zip(hits["query"], hits["target"])]]
    hits["positive"] = [groups[q][:2] == groups[t][:2] for q, t in zip(hits["query"], hits["target"])]
    universe = pd.Series(list(groups.values()), index=list(groups))
    out = {}
    for query, block in hits.groupby("query"):
        n_pos = int(((universe.str[:2] == groups[query][:2]) & (universe != groups[query])).sum())
        n_neg = int((universe.str[:2] != groups[query][:2]).sum())
        if n_pos == 0:
            continue
        # pairs not reported get the worst score; ties count half (Mann-Whitney)
        score = -block["evalue"].to_numpy()
        pos, neg = score[block["positive"].to_numpy()], score[~block["positive"].to_numpy()]
        missing_pos, missing_neg = n_pos - len(pos), n_neg - len(neg)
        greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
        greater += len(pos) * missing_neg + 0.5 * missing_pos * missing_neg
        out[query] = greater / (n_pos * n_neg)
    return pd.Series(out)


def main():
    RESULTS.mkdir(exist_ok=True)
    af2 = read_ss(OVERLAP / "3di" / "af2")
    esm = read_fasta(OVERLAP / "3di" / "esm3di_3di.fasta")
    labels_3di = read_ss(OVERLAP / "v2" / "db" / "bfvd")
    queries = list(read_fasta(FA / "refolded_fullglyco_aa.fas"))
    alignments = pd.read_table(WORK / "v2_aln.tsv", header=None,
                               names=["query", "target", "fident", "alnlen", "qstart", "qend", "tstart", "tend",
                                      "qlen", "tlen", "evalue", "bits", "qaln", "taln"])
    alignments["query"] = alignments["query"].map(strip)

    table = residue_table(queries, af2, esm, labels_3di, alignments)
    table.to_csv(WORK / "residues.csv.gz", index=False)
    print(f"{table['sequence'].nunique()} sequences, {len(table)} residues; "
          f"with a BFVD v2 label: {table['has_label'].mean():.3f}")

    by_plddt = agreement_summary(table, "plddt_bin")
    by_identity = agreement_summary(table, "identity_bin")
    trained = table[table["has_label"] & (table["label_plddt"] >= 50)]
    by_both = agreement_summary(trained, ["identity_bin", "plddt_bin"])
    # control: high-confidence residues in near-identical entries, both structures confident
    control = table[(table["hit_identity"] >= 0.98) & (table["label_plddt"] >= 90) & (table["af2_plddt"] >= 90)]
    overall = pd.DataFrame({
        "all residues": [table["esm_vs_af2"].mean(), np.nan, np.nan, len(table)],
        "labelled, pLDDT >= 50 (in the loss)": [trained["esm_vs_af2"].mean(), trained["label_vs_af2"].mean(),
                                                trained["esm_vs_label"].mean(), len(trained)],
        "control: identity >= 98%, BFVD and AF2 pLDDT >= 90": [control["esm_vs_af2"].mean(),
                                                                control["label_vs_af2"].mean(),
                                                                control["esm_vs_label"].mean(), len(control)],
    }, index=["esm3di_vs_af2", "label_vs_af2", "esm3di_vs_label", "residues"]).T
    for name, frame in [("overall", overall), ("by_plddt", by_plddt), ("by_identity", by_identity),
                        ("by_identity_and_plddt", by_both)]:
        frame.to_csv(RESULTS / f"label_agreement_{name}.csv")
        print(f"\n== {name}\n{frame.round(3).to_string()}")

    # per protein (E, E1, E2) and the BFVD entry type: polyprotein chunks have a _N suffix
    table["protein"] = table["sequence"].map(lambda s: LABELS.get(s, "??")[:2])
    table["entry_kind"] = np.where(table["bfvd_entry"].fillna("").str.contains(r"_\d+$"), "polyprotein chunk",
                                   np.where(table["has_label"], "single entry", "no label"))
    by_protein = table.groupby(["protein", "entry_kind"]).agg(
        residues=("position", "size"),
        trained_share=("label_plddt", lambda x: (x >= 50).mean()),
        median_label_plddt=("label_plddt", "median"),
        median_af2_plddt=("af2_plddt", "median"),
        label_vs_af2=("label_vs_af2", "mean"),
        esm3di_vs_af2=("esm_vs_af2", "mean"),
    )
    by_protein.to_csv(RESULTS / "label_agreement_by_protein.csv")
    print(f"\n== by protein and BFVD entry kind\n{by_protein.round(3).to_string()}")

    # per sequence: label quality against the ESM3Di - AF2 detection gap
    groups = {name: label[:6] for name, label in LABELS.items() if label[4:6] != "UN"}
    auc = pd.DataFrame({m: per_query_auc(m, groups) for m in ("af2", "esm3di")})
    seq = table.groupby("sequence").agg(
        protein=("protein", "first"),
        labelled=("has_label", "mean"),
        trained=("label_plddt", lambda x: (x >= 50).mean()),
        label_vs_af2_trained=("label_vs_af2", lambda x: x[table.loc[x.index, "label_plddt"] >= 50].mean()),
        esm3di_vs_af2=("esm_vs_af2", "mean"),
        af2_plddt=("af2_plddt", "mean"),
    ).join(auc.rename(columns=lambda c: f"auc_{c}"), how="inner")
    seq["auc_gap"] = seq["auc_af2"] - seq["auc_esm3di"]
    seq.to_csv(RESULTS / "label_agreement_per_sequence.csv")
    predictors = ["labelled", "trained", "label_vs_af2_trained", "esm3di_vs_af2", "af2_plddt"]
    correlations = pd.DataFrame({
        "all": seq[predictors + ["auc_esm3di", "auc_gap"]].corr("spearman").loc[predictors, ["auc_esm3di", "auc_gap"]].stack(),
        **{p: block[predictors + ["auc_esm3di", "auc_gap"]].corr("spearman").loc[predictors, ["auc_esm3di", "auc_gap"]].stack()
           for p, block in seq.groupby("protein")},
    })
    correlations.to_csv(RESULTS / "label_agreement_vs_detection.csv")
    print(f"\n== per sequence (n={len(seq)}), Spearman with ESM3Di per-sequence AUC and the AF2 - ESM3Di gap\n"
          f"{correlations.round(3).to_string()}")
    quartiles = seq.assign(q=pd.qcut(seq["label_vs_af2_trained"], 4, labels=["Q1 (worst)", "Q2", "Q3", "Q4 (best)"]))
    print("\n== by quartile of label-AF2 agreement\n",
          quartiles.groupby("q", observed=True)[["label_vs_af2_trained", "esm3di_vs_af2", "auc_af2",
                                                  "auc_esm3di", "auc_gap"]].median().round(3).to_string())


LABELS = {strip(k): v for k, v in glycoprotein_labels(
    {p: FA / f"refolded_fullglyco_{p}_aa.fas" for p in ("E", "E1", "E2")}).items()}
PDBS = {strip(Path(p).name): p for p in (OVERLAP / "3di" / "pdbs.txt").read_text().split()}

if __name__ == "__main__":
    main()

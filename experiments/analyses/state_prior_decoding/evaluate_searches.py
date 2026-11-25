"""Foldseek searches with prior-corrected ESM3Di 3Di: Flaviviridae glycoproteins and a SCOPe subset.

For each tau: decode the cached probabilities, write a Foldseek database and search all-vs-all, with the
settings of the original benchmarks (glycoproteins: `esm3di foldtree`'s foldseek_allvall rule; SCOPe:
benchmarks/quality/scope_family.ipynb). Writes one CSV row per tau and benchmark to RESULTS.

    python evaluate_searches.py 0 0.25 0.5 ...
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from prior_decoding import decode, entropy_bits, identity, load_probabilities, read_fasta, read_foldseek_ss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phylogeny" / "shared"))
from monophyly import glycoprotein_labels  # noqa: E402

from esm3di.inference.foldseek_db import write_foldseek_db  # noqa: E402

WORK = Path("/scratch/fweikert/state_prior_decoding")
FOLDSEEK = "/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/866b21b8980960999ad4b71443d8f6bd_/bin/foldseek"
THREADS = 16
GLYCO_INPUTS = Path(__file__).resolve().parents[1] / "phylogeny" / "flaviviridae" / "inputs"
GLYCO_AF2_DB = Path("/scratch/fweikert/data/bfvd_overlap/3di/af2")      # 3Di of the AlphaFold2 structures
SCOPE = Path("/scratch/fweikert/data/scope_benchmark")
RESULTS = Path(__file__).resolve().parent / "results"
COLUMNS = ["query", "target", "fident", "alnlen", "mismatch", "gapopen", "qstart", "qend", "tstart", "tend",
           "evalue", "bits"]


def run(*args):
    subprocess.run([FOLDSEEK, *map(str, args)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def write_db(aa_records, three_di, prefix):
    write_foldseek_db(aa_records, [(name, three_di[name]) for name, _ in aa_records], str(prefix))


# ---------------------------------------------------------------------------------------------------------
# Flaviviridae glycoproteins
# ---------------------------------------------------------------------------------------------------------

def auc(positive, score):
    """Mann-Whitney AUC, ties count half."""
    ranks = pd.Series(score).rank().to_numpy()
    n1 = positive.sum()
    n0 = len(positive) - n1
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def glyco_pairs(table, group):
    """One row per unordered pair of classified sequences (as in flaviviridae_group_auc.ipynb)."""
    table = table.copy()
    for column in ("query", "target"):
        table[column] = table[column].str.replace(".pdb", "", regex=False)
    table = table[table["query"].isin(group) & table["target"].isin(group) & (table["query"] != table["target"])]
    q, t = table["query"].to_numpy(), table["target"].to_numpy()
    table = table.assign(a=np.where(q < t, q, t), b=np.where(q < t, t, q), forward=q < t)
    table = table.sort_values("forward", ascending=False, kind="stable").drop_duplicates(["a", "b"])
    ids = sorted(group)
    pairs = pd.MultiIndex.from_tuples([(a, b) for i, a in enumerate(ids) for b in ids[i + 1:]], names=["a", "b"])
    table = table.set_index(["a", "b"]).reindex(pairs)
    return pd.DataFrame({
        "a": [a for a, _ in pairs], "b": [b for _, b in pairs],
        "evalue": table["evalue"].fillna(np.inf).to_numpy(), "fident": table["fident"].fillna(0).to_numpy(),
        "same": [group[a] == group[b] for a, b in pairs],
        "same_protein": [group[a][:2] == group[b][:2] for a, b in pairs],
    })


def sensitivity_to_first_fp(pairs, group):
    """Mean over queries: share of distant homologues with an E-value below the query's best other-protein hit."""
    ids = sorted(group)
    position = {s: i for i, s in enumerate(ids)}
    matrix = np.full((len(ids), len(ids)), -np.inf)
    i, j = pairs["a"].map(position).to_numpy(), pairs["b"].map(position).to_numpy()
    matrix[i, j] = matrix[j, i] = -pairs["evalue"].to_numpy()
    codes = np.array([group[s] for s in ids])
    proteins = np.array([group[s][:2] for s in ids])
    values = []
    for k in range(len(ids)):
        homologue = (proteins == proteins[k]) & (codes != codes[k])
        if homologue.any():
            values.append(np.mean(matrix[k, homologue] > matrix[k, proteins != proteins[k]].max()))
    return float(np.mean(values))


def evaluate_glyco(tau):
    labels = glycoprotein_labels({p: GLYCO_INPUTS / f"refolded_fullglyco_{p}_aa.fas" for p in ("E", "E1", "E2")})
    group = {tip: label[:6] for tip, label in labels.items() if label[4:6] != "UN"}
    aa = read_fasta(GLYCO_INPUTS / "refolded_fullglyco_aa.fas")
    three_di = decode(load_probabilities(WORK / "glyco_probabilities.npz"), tau)
    run_dir = WORK / f"glyco_tau{tau}"
    run_dir.mkdir(exist_ok=True)
    db, output = run_dir / "db", run_dir / "allvall.tsv"
    if not output.exists():
        write_db(aa, three_di, db)
        run("easy-search", db, db, output, run_dir / "tmp", "--threads", THREADS, "--format-output", ",".join(COLUMNS),
            "--exhaustive-search", "--alignment-type", 2, "-e", "inf")
    pairs = glyco_pairs(pd.read_table(output, header=None, names=COLUMNS), group)
    distant = pairs["same_protein"] & ~pairs["same"]
    keep = ~pairs["same"].to_numpy()
    within = pairs["same_protein"].to_numpy()
    af2 = {name.removesuffix(".pdb"): s for name, s in read_foldseek_ss(GLYCO_AF2_DB).items()}
    predicted = {name.removesuffix(".pdb"): s for name, s in three_di.items()}
    return {
        "benchmark": "Flaviviridae glycoproteins", "tau": tau,
        "entropy (bits)": entropy_bits(three_di.values()),
        "identity to AF2 3Di": identity(predicted, af2)[0],
        "distant homologues AUC (E-value)": auc(distant.to_numpy()[keep], -pairs["evalue"].to_numpy()[keep]),
        "distant homologues sensitivity to 1st FP": sensitivity_to_first_fp(pairs, group),
        "groups within protein AUC (fident)": auc(pairs["same"].to_numpy()[within], pairs["fident"].to_numpy()[within]),
        "other-protein pairs E<1e-3": int((pairs["evalue"].to_numpy()[~within] < 1e-3).sum()),
    }


# ---------------------------------------------------------------------------------------------------------
# SCOPe (viral subset), sensitivity up to the first false positive as in scope_family.ipynb
# ---------------------------------------------------------------------------------------------------------

def scope_classes():
    cla = pd.read_csv(SCOPE / "scope" / "dir.cla.scope.txt", sep="\t", header=None, skiprows=4,
                      names=["id", "parent", "something", "class", "sunid", "hierarchy"])
    parts = cla["class"].str.split(".", expand=True)
    return pd.DataFrame({"fo": parts[1], "sf": parts[2], "fa": parts[3]}).set_index(cla["id"])


def scope_sensitivity(alignment_tsv, classes):
    """Mean per-query sensitivity up to the first false positive (wrong fold), at family, superfamily, fold
    level: a reimplementation of calc_fp_rates of scope_family.ipynb (hits in Foldseek's output order)."""
    hits = pd.read_csv(alignment_tsv, sep="\t", header=None, names=["qid", "tid"])
    q, t = classes.reindex(hits["qid"]).to_numpy(), classes.reindex(hits["tid"]).to_numpy()
    same_fo, same_sf, same_fa = q[:, 0] == t[:, 0], q[:, 1] == t[:, 1], q[:, 2] == t[:, 2]
    seen_fp = pd.Series(~same_fo).groupby(hits["qid"], sort=False).cumsum().to_numpy() > 0
    levels = {"Fold": same_fo & ~same_sf, "Superfamily": same_fo & same_sf & ~same_fa,
              "Family": same_fo & same_sf & same_fa}
    result = {}
    for level, count in levels.items():
        frame = pd.DataFrame({"qid": hits["qid"], "tp": count & ~seen_fp, "total": count})
        agg = frame.groupby("qid", sort=False).sum()
        result[f"SCOPe {level.lower()} sensitivity"] = float((agg["tp"] / agg["total"].replace(0, 1)).mean())
    return result


def scope_search(query_db, target_db, run_dir):
    output = run_dir / "aln.tsv"
    if not output.exists():
        run("search", "--exhaustive-search", "-e", "INF", "--threads", THREADS, query_db, target_db,
            run_dir / "aln", run_dir / "tmp")
        run("convertalis", "--format-output", "query,target", query_db, target_db, run_dir / "aln", output)
    return output


def scope_subset_db(source, name):
    """Subset of a SCOPe Foldseek database to the domains of the 4000-domain subset (by lookup name)."""
    keep = {n for n, _ in read_fasta(WORK / "scope_subset_aa.fasta")}
    prefix = WORK / "scope_reference" / name
    if not Path(f"{prefix}.dbtype").exists():
        prefix.parent.mkdir(exist_ok=True)
        keys = [line.split("\t")[0] for line in open(f"{source}.lookup") if line.split("\t")[1] in keep]
        assert len(keys) == len(keep), (len(keys), len(keep))
        (prefix.parent / f"{name}.keys").write_text("\n".join(keys) + "\n")
        for suffix in ("", "_ss", "_h", "_ca"):
            if Path(f"{source}{suffix}.dbtype").exists():
                run("createsubdb", prefix.parent / f"{name}.keys", f"{source}{suffix}", f"{prefix}{suffix}",
                    "--subdb-mode", 1)
    return prefix


def evaluate_scope(tau, classes):
    aa = read_fasta(WORK / "scope_subset_aa.fasta")
    three_di = decode(load_probabilities(WORK / "scope_probabilities.npz"), tau)
    run_dir = WORK / f"scope_tau{tau}"
    run_dir.mkdir(exist_ok=True)
    if not (run_dir / "db.dbtype").exists():
        write_db(aa, three_di, run_dir / "db")
    structures = {n: s for n, s in read_foldseek_ss(scope_subset_db(SCOPE / "foldseek" / "scope40_viral",
                                                                    "structures")).items()}
    return {"benchmark": "SCOPe viral subset", "tau": tau, "entropy (bits)": entropy_bits(three_di.values()),
            "identity to structure 3Di": identity(three_di, structures)[0],
            **scope_sensitivity(scope_search(run_dir / "db", run_dir / "db", run_dir), classes)}


def evaluate_scope_references(classes):
    """Foldseek on the experimental structures and ProstT5, on the same subset."""
    rows = []
    structures = scope_subset_db(SCOPE / "foldseek" / "scope40_viral", "structures")
    prostt5 = scope_subset_db(SCOPE / "foldseek" / "scope40_viral_prostt5", "prostt5")
    for name, query, target in [("Foldseek (structures)", structures, structures), ("ProstT5", prostt5, structures)]:
        run_dir = WORK / "scope_reference" / f"search_{name.split()[0].lower()}"
        run_dir.mkdir(exist_ok=True)
        rows.append({"benchmark": "SCOPe viral subset", "method": name,
                     **scope_sensitivity(scope_search(query, target, run_dir), classes)})
    return rows


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    taus = [float(x) for x in sys.argv[1:]] or [0.0]
    classes = scope_classes()
    for tau in taus:
        for row in (evaluate_glyco(tau), evaluate_scope(tau, classes)):
            print(row, flush=True)
            path = RESULTS / f"{row['benchmark'].split()[0].lower()}_tau_sweep.csv"
            frame = pd.DataFrame([row])
            if path.exists():
                old = pd.read_csv(path)
                frame = pd.concat([old[old["tau"] != tau], frame]).sort_values("tau")
            frame.to_csv(path, index=False)
    if not (RESULTS / "scope_references.csv").exists():
        pd.DataFrame(evaluate_scope_references(classes)).to_csv(RESULTS / "scope_references.csv", index=False)

"""Do sequence profile searches close the gap between amino-acid search and 3Di search for distant homologues?

The distant-homologue benchmarks compared 3Di searches only with pairwise MMseqs2. Practical sequence-based
discovery uses profiles built from the query's homologues. This adds two such baselines, on the same pairs:

  MMseqs2 profile   mmseqs search --num-iterations 3 --prefilter-mode 2 -e inf (profile inclusion E < 1e-3)
  jackhmmer         HMMER 3.4, -N 3 --max --incE 1e-3 --incdomE 1e-3, all hits reported
and, to test whether the two kinds of search find different pairs, "ESM3Di or jackhmmer": per pair the better of
the two E-values.

Benchmarks (pairs and scores as in their notebooks; distant homologues = same protein, other group; negatives =
pairs of different proteins; a pair scores by the hit of the first sequence against the second, else the
reverse; pairs without a hit count as unrelated):
  Flaviviridae E/E1/E2 glycoproteins (phylogeny/flaviviridae/flaviviridae_group_auc.ipynb), groups of Mifsud et al.
  Rhabdoviridae N/P/M/G (phylogeny/viro3d/rhabdoviridae_distant_homologs.ipynb), groups = genera

Needs the modules gcc/11.5.0, mmseqs2/18-8cc5c and hmmer/3.4 on PATH; outputs of the searches under WORK.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PHYLOGENY = HERE.parent / "phylogeny"
sys.path.insert(0, str(PHYLOGENY / "shared"))
from monophyly import glycoprotein_labels  # noqa: E402

WORK = Path("/scratch/fweikert/seqprofile")
RESULTS = HERE / "results"
THREADS = 16
BOOTSTRAPS = 200
DETECTION_EVALUE = 1e-3
NEW = ["MMseqs2 profile", "jackhmmer"]


def read_fasta(path):
    out, name = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0].removesuffix(".pdb")
            out[name] = []
        elif line:
            out[name].append(line)
    return {k: "".join(v) for k, v in out.items()}


def flaviviridae():
    inputs = PHYLOGENY / "flaviviridae" / "inputs"
    labels = glycoprotein_labels({p: inputs / f"refolded_fullglyco_{p}_aa.fas" for p in ("E", "E1", "E2")})
    labels = {k.removesuffix(".pdb"): v for k, v in labels.items() if v[4:6] != "UN"}
    old = Path("/scratch/fweikert/phylogeny/flaviviridae")
    cols = ["query", "target", "fident", "alnlen", "mismatch", "gapopen", "qstart", "qend", "tstart", "tend", "evalue", "bits"]
    identity = pd.read_csv(PHYLOGENY / "flaviviridae" / "results" / "flaviviridae_pair_identity.csv")
    return {
        "name": "Flaviviridae", "fasta": inputs / "refolded_fullglyco_aa.fas",
        "protein": {k: v[:2] for k, v in labels.items()}, "group": {k: v[:6] for k, v in labels.items()},
        "searches": {"structure 3Di (AlphaFold2)": (old / "af2_fullglyco" / "allvall_1.csv", cols),
                     "ESM3Di": (old / "esm3di_fullglyco" / "allvall_1.csv", cols),
                     "ProstT5": (old / "prostt5_fullglyco" / "allvall_1.csv", cols),
                     "MMseqs2": (old / "mmseqs_fullglyco" / "allvall_1.csv", cols)},
        "identity": identity, "identity_kind": "MAFFT alignment of each protein",
    }


def rhabdoviridae():
    work = Path("/scratch/fweikert/viro3d")
    sel = pd.read_csv(work / "selection.csv")
    sel = sel[sel["ICTV Family"] == "Rhabdoviridae"]
    cols = ["query", "target", "fident", "alnlen", "qstart", "qend", "tstart", "tend", "qlen", "tlen", "evalue", "bits"]
    identity = pd.read_csv(PHYLOGENY / "viro3d" / "results" / "rhabdoviridae_pair_identity.csv")
    return {
        "name": "Rhabdoviridae", "fasta": work / "rhabdo_aa.fasta",
        "protein": dict(zip(sel["Viro3D ID"], sel["protein"])), "group": dict(zip(sel["Viro3D ID"], sel["ICTV Genus"])),
        "searches": {m if m != "ColabFold" else "structure 3Di (ColabFold)": (work / "rhabdo" / m / "allvall.tsv", cols)
                     for m in ("ColabFold", "ESM3Di", "ProstT5", "MMseqs2")},
        "identity": identity, "identity_kind": "Foldseek alignment of the ColabFold models",
    }


def run_mmseqs_profile(fasta, out_dir):
    out = out_dir / "mmseqs_profile.tsv"
    if not out.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        db = out_dir / "mmseqs_db"
        for args in (["createdb", fasta, db],
                     ["search", db, db, out_dir / "mmseqs_res", out_dir / "mmseqs_tmp", "--num-iterations", 3,
                      "--prefilter-mode", 2, "-e", "inf", "--threads", THREADS],
                     ["convertalis", db, db, out_dir / "mmseqs_res", out, "--format-output", "query,target,evalue"]):
            subprocess.run(["mmseqs", *map(str, args)], check=True, capture_output=True)
    return pd.read_table(out, header=None, names=["query", "target", "evalue"], dtype={"query": str, "target": str})


def run_jackhmmer(fasta, out_dir):
    out = out_dir / "jackhmmer.tsv"
    if not out.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        records = list(read_fasta(fasta).items())
        chunks = [records[i::THREADS] for i in range(THREADS)]

        def job(k):
            q = out_dir / f"jackhmmer_q{k}.fa"
            q.write_text("".join(f">{n}\n{s}\n" for n, s in chunks[k]))
            tbl = out_dir / f"jackhmmer_{k}.tbl"
            subprocess.run(["jackhmmer", "-N", "3", "--max", "--incE", "0.001", "--incdomE", "0.001", "-E", "1e10",
                            "--domE", "1e10", "--cpu", "1", "--noali", "--tblout", tbl, "-o", "/dev/null", q, fasta],
                           check=True, capture_output=True)
            rows = [line.split()[:5] for line in open(tbl) if not line.startswith("#")]
            return [(r[2], r[0], float(r[4])) for r in rows]          # query, target, full-sequence E-value

        with ThreadPoolExecutor(THREADS) as pool:
            hits = [h for part in pool.map(job, range(THREADS)) for h in part]
        pd.DataFrame(hits, columns=["query", "target", "evalue"]).to_csv(out, sep="\t", header=False, index=False)
    return pd.read_table(out, header=None, names=["query", "target", "evalue"], dtype={"query": str, "target": str})


def weighted_auc(score, positive, weights):
    unique, rank = np.unique(score, return_inverse=True)
    pos = np.bincount(rank, weights=weights * positive, minlength=len(unique))
    neg = np.bincount(rank, weights=weights * ~positive, minlength=len(unique))
    below = np.cumsum(neg) - neg
    return float(np.sum(pos * (below + neg / 2)) / (pos.sum() * neg.sum()))


def evaluate(bench):
    ids = sorted(bench["group"])
    n = len(ids)
    pos = {x: i for i, x in enumerate(ids)}
    protein = np.array([bench["protein"][i] for i in ids])
    group = np.array([bench["group"][i] for i in ids])
    run_dir = WORK / bench["name"].lower()
    tables = {m: pd.read_table(path, header=None, names=cols, dtype={"query": str, "target": str})[["query", "target", "evalue"]]
              for m, (path, cols) in bench["searches"].items()}
    tables["MMseqs2 profile"] = run_mmseqs_profile(bench["fasta"], run_dir)
    tables["jackhmmer"] = run_jackhmmer(bench["fasta"], run_dir)
    methods = list(tables)

    iu = np.triu_indices(n, 1)
    pair_e = {}
    for m, t in tables.items():
        t = t.assign(query=t["query"].str.removesuffix(".pdb"), target=t["target"].str.removesuffix(".pdb"))
        t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
        E = np.full((n, n), np.inf)
        t = t.groupby(["query", "target"], as_index=False)["evalue"].min()
        E[t["query"].map(pos).to_numpy(), t["target"].map(pos).to_numpy()] = t["evalue"]
        pair_e[m] = np.where(np.isfinite(E[iu]), E[iu], E.T[iu])
    # complementarity: a pair counts as found if either search finds it (the better of the two E-values)
    pair_e["ESM3Di or jackhmmer"] = np.minimum(pair_e["ESM3Di"], pair_e["jackhmmer"])
    methods.append("ESM3Di or jackhmmer")
    # the same union for ProstT5, to separate "predicted 3Di complements profiles" from
    # "ESM3Di specifically complements profiles"
    pair_e["ProstT5 or jackhmmer"] = np.minimum(pair_e["ProstT5"], pair_e["jackhmmer"])
    methods.append("ProstT5 or jackhmmer")
    struct = next(m for m in pair_e if m.startswith("structure 3Di"))
    pair_e["structure 3Di or jackhmmer"] = np.minimum(pair_e[struct], pair_e["jackhmmer"])
    methods.append("structure 3Di or jackhmmer")
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (group[:, None] == group[None, :])[iu]
    distant, other = same_p & ~same_g, ~same_p
    keep = (distant | other).astype(float)

    ident = bench["identity"]
    ident = {tuple(sorted((a, b))): v for a, b, v in zip(ident["a"].str.removesuffix(".pdb"), ident["b"].str.removesuffix(".pdb"), ident["identity"])}
    identity = np.array([ident.get((ids[a], ids[b]), np.nan) for a, b in zip(*iu)])

    rng = np.random.default_rng(0)
    weights = [(c[iu[0]] * c[iu[1]]).astype(float) for c in (rng.multinomial(n, np.full(n, 1 / n)) for _ in range(BOOTSTRAPS))]
    full_d = (protein[:, None] == protein[None, :]) & (group[:, None] != group[None, :])
    full_o = protein[:, None] != protein[None, :]
    rows, boot, per_query = [], {}, {}
    below20 = distant & (identity < 20)
    for m in methods:
        score = -pair_e[m]
        boot[m] = np.array([weighted_auc(score, distant, w * keep) for w in weights])
        S = np.full((n, n), np.inf)
        S[iu] = pair_e[m]
        S.T[iu] = pair_e[m]
        per_query[m] = np.array([np.mean(S[i, full_d[i]] < S[i, full_o[i]].min()) if full_d[i].any() else np.nan for i in range(n)])
        rows.append({"benchmark": bench["name"], "method": m,
                     "distant AUC": weighted_auc(score, distant, keep),
                     "AUC CI low": np.percentile(boot[m], 2.5), "AUC CI high": np.percentile(boot[m], 97.5),
                     "sensitivity to 1st FP": np.nanmean(per_query[m]),
                     "distant detected at E<1e-3 (%)": 100 * np.mean(pair_e[m][distant] < DETECTION_EVALUE),
                     "below 20% identity: detected (%)": 100 * np.mean(pair_e[m][below20] < DETECTION_EVALUE),
                     "below 20% identity: AUC": weighted_auc(score, below20, ((below20 | other)).astype(float)),
                     "other-protein pairs E<1e-3": int((pair_e[m][other] < DETECTION_EVALUE).sum())})
    main = pd.DataFrame(rows)
    diffs = pd.DataFrame([{"benchmark": bench["name"], "comparison": f"ESM3Di - {o}",
                           "difference": main.set_index("method").loc["ESM3Di", "distant AUC"] - main.set_index("method").loc[o, "distant AUC"],
                           "CI low": np.percentile(boot["ESM3Di"] - boot[o], 2.5), "CI high": np.percentile(boot["ESM3Di"] - boot[o], 97.5)}
                          for o in methods if o != "ESM3Di"])
    by_protein = pd.DataFrame([{"benchmark": bench["name"], "protein": p, "method": m,
                                "sensitivity to 1st FP": np.nanmean(per_query[m][protein == p]),
                                "median identity of distant pairs (%)": np.nanmedian(identity[distant & (protein[iu[0]] == p)])}
                               for p in sorted(set(protein)) for m in methods])
    info = (f"{bench['name']}: {n} sequences, {distant.sum()} distant pairs ({below20.sum()} below 20% identity, "
            f"{bench['identity_kind']}), {other.sum()} pairs of different proteins")
    return main, diffs, by_protein, info


def main():
    RESULTS.mkdir(exist_ok=True)
    outputs = [evaluate(bench()) for bench in (flaviviridae, rhabdoviridae)]
    main_table = pd.concat([o[0] for o in outputs]).set_index(["benchmark", "method"])
    diffs = pd.concat([o[1] for o in outputs]).set_index(["benchmark", "comparison"])
    by_protein = pd.concat([o[2] for o in outputs]).set_index(["benchmark", "protein", "method"])
    for o in outputs:
        print(o[3])
    pd.set_option("display.width", 250)
    print("\n", main_table.round(3).to_string())
    print("\n", diffs.round(3).to_string())
    print("\n", by_protein["sensitivity to 1st FP"].unstack("method").round(3).to_string())
    main_table.round(4).to_csv(RESULTS / "sequence_profile_baselines.csv")
    diffs.round(4).to_csv(RESULTS / "sequence_profile_baselines_differences.csv")
    by_protein.round(4).to_csv(RESULTS / "sequence_profile_baselines_by_protein.csv")


if __name__ == "__main__":
    main()

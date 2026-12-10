"""Is ESM3Di more complementary to profile search than ProstT5 is?

The union "ESM3Di or jackhmmer" reaches close to structure-derived 3Di on both benchmarks. That only argues
for ESM3Di specifically if the same union built from ProstT5 does worse. If the two unions are level, then
"predicted 3Di complements sequence profiles" is a property of predicted 3Di in general and the choice of
predictor does not matter in the configuration people would actually deploy (profiles plus structure).

Arms per family: structure-derived 3Di, ESM3Di, ProstT5, jackhmmer, and each 3Di source unioned with
jackhmmer (per pair, the better E-value). Scoring follows the benchmark notebooks exactly: distant homologues
are same protein / other group, negatives are pairs of different proteins, and a pair takes the hit of the
alphabetically first sequence against the second, falling back to the reverse.
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSES = HERE.parent
sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
from monophyly import glycoprotein_labels
from prior_decoding import read_fasta

JACKHMMER = ("/dcsrsoft/spack/20260114/spack/opt/spack/linux-zen2/"
             "hmmer-3.4-pefaxp6s35mjxoe5jssliro22bnvwpgp/bin/jackhmmer")
FOLDSEEK = ("/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/"
            "866b21b8980960999ad4b71443d8f6bd_/bin/foldseek")
WORK = Path("/scratch/fweikert/union")
DETECT = 1e-3
BOOTSTRAPS = 200
ALN14 = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits qaln taln".split()
ALN12 = "query target fident alnlen qstart qend tstart tend qlen tlen evalue bits".split()


def flaviviridae():
    inputs = ANALYSES / "phylogeny/flaviviridae/inputs"
    labels = glycoprotein_labels({p: inputs / f"refolded_fullglyco_{p}_aa.fas" for p in ("E", "E1", "E2")})
    labels = {k.removesuffix(".pdb"): v for k, v in labels.items() if v[4:6] != "UN"}
    d = WORK / "flavi"
    search(d / "prostt5_db", d / "prostt5_allvall.tsv", d)
    return {"name": "Flaviviridae", "fasta": inputs / "refolded_fullglyco_aa.fas", "dir": d,
            "protein": {k: v[:2] for k, v in labels.items()},
            "group": {k: v[:6] for k, v in labels.items()},
            "searches": {"structure 3Di": (Path("/scratch/fweikert/searchable/flavi_ColabFold.tsv"), ALN14),
                         "ESM3Di": (Path("/scratch/fweikert/searchable/flavi_ESM3Di.tsv"), ALN14),
                         "ProstT5": (d / "prostt5_allvall.tsv", ALN12)}}


def rhabdoviridae():
    w = Path("/scratch/fweikert/viro3d")
    sel = pd.read_csv(w / "selection.csv")
    sel = sel[sel["ICTV Family"] == "Rhabdoviridae"]
    return {"name": "Rhabdoviridae", "fasta": w / "rhabdo_aa.fasta", "dir": WORK / "rhabdo",
            "protein": dict(zip(sel["Viro3D ID"], sel["protein"])),
            "group": dict(zip(sel["Viro3D ID"], sel["ICTV Genus"])),
            "searches": {"structure 3Di": (w / "rhabdo/ColabFold/allvall.tsv", ALN12),
                         "ESM3Di": (w / "rhabdo/ESM3Di/allvall.tsv", ALN12),
                         "ProstT5": (w / "rhabdo/ProstT5/allvall.tsv", ALN12)}}


def search(db, out, tmp_parent):
    if out.exists():
        return out
    subprocess.run([FOLDSEEK, "easy-search", str(db), str(db), str(out), str(tmp_parent / "tmp_search"),
                    "--threads", "16", "--exhaustive-search", "--alignment-type", "2", "-e", "inf",
                    "--format-output", ",".join(ALN12)], check=True, capture_output=True)
    return out


def run_jackhmmer(fasta, out_dir, jobs=12):
    """-N 3 --max, inclusion E < 1e-3, all hits reported: the settings of the original baseline run."""
    out = out_dir / "jackhmmer.tsv"
    if out.exists():
        return pd.read_csv(out, sep="\t")
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = read_fasta(fasta)
    qdir = out_dir / "queries"; qdir.mkdir(exist_ok=True)
    cmds = []
    for k, (name, seq) in enumerate(recs):
        q, tbl = qdir / f"q{k}.fa", qdir / f"q{k}.tbl"
        if not tbl.exists():
            q.write_text(f">{name}\n{seq}\n")
            cmds.append(f"{JACKHMMER} -N 3 --max --incE 0.001 --incdomE 0.001 -E 1e10 --domE 1e10 "
                        f"--cpu 1 --noali --tblout {tbl} -o /dev/null {q} {fasta}")
    if cmds:
        script = out_dir / "jobs.sh"
        script.write_text("\n".join(cmds) + "\n")
        print(f"    jackhmmer: {len(cmds)} queries, {jobs} at a time", flush=True)
        subprocess.run(f"xargs -a {script} -d '\\n' -P {jobs} -I CMD bash -c CMD", shell=True, check=True)
    rows = []
    for k, (name, _) in enumerate(recs):
        for line in open(qdir / f"q{k}.tbl"):
            if not line.startswith("#"):
                f = line.split()
                rows.append((name, f[0], float(f[4])))
    t = pd.DataFrame(rows, columns=["query", "target", "evalue"])
    t.to_csv(out, sep="\t", index=False)
    return t


def wauc(score, positive, mask, w=None):
    w = mask.astype(float) if w is None else w * mask
    u, r = np.unique(score, return_inverse=True)
    p_ = np.bincount(r, weights=w * positive, minlength=len(u))
    q_ = np.bincount(r, weights=w * ~positive, minlength=len(u))
    below = np.cumsum(q_) - q_
    return float(np.sum(p_ * (below + q_ / 2)) / (p_.sum() * q_.sum()))


def evaluate(bench):
    print(f"\n{bench['name']}", flush=True)
    ids = sorted(bench["protein"])
    pos = {x: i for i, x in enumerate(ids)}
    n = len(ids)
    protein = np.array([bench["protein"][k] for k in ids])
    group = np.array([bench["group"][k] for k in ids])
    iu = np.triu_indices(n, 1)
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (group[:, None] == group[None, :])[iu]
    distant, other = same_p & ~same_g, ~same_p

    tables = {}
    for m, (path, cols) in bench["searches"].items():
        t = pd.read_table(path, header=None, names=cols, usecols=range(len(ALN12)),
                          dtype={"query": str, "target": str})
        for c in ("query", "target"):
            t[c] = t[c].str.removesuffix(".pdb")
        tables[m] = t[["query", "target", "evalue"]]
    tables["jackhmmer"] = run_jackhmmer(bench["fasta"], bench["dir"])

    pair_e = {}
    for m, t in tables.items():
        t = t.copy()
        # the Flaviviridae FASTA headers carry a .pdb suffix; normalise every table the same way
        for c in ("query", "target"):
            t[c] = t[c].astype(str).str.split().str[0].str.removesuffix(".pdb")
        t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
        E = np.full((n, n), np.inf)
        E[t["query"].map(pos).to_numpy().astype(int), t["target"].map(pos).to_numpy().astype(int)] = t["evalue"]
        pair_e[m] = np.where(np.isfinite(E[iu]), E[iu], E.T[iu])
    for m in ("structure 3Di", "ESM3Di", "ProstT5"):
        pair_e[f"{m} or jackhmmer"] = np.minimum(pair_e[m], pair_e["jackhmmer"])

    rng = np.random.default_rng(0)
    counts = [rng.multinomial(n, np.full(n, 1 / n)) for _ in range(BOOTSTRAPS)]
    wpairs = [(c[iu[0]] * c[iu[1]]).astype(float) for c in counts]
    full_d = (protein[:, None] == protein[None, :]) & (group[:, None] != group[None, :])
    full_o = protein[:, None] != protein[None, :]

    order = ["structure 3Di", "ESM3Di", "ProstT5", "jackhmmer",
             "structure 3Di or jackhmmer", "ESM3Di or jackhmmer", "ProstT5 or jackhmmer"]
    rows, boots = [], {}
    for m in order:
        a = wauc(-pair_e[m], distant, distant | other)
        b = [wauc(-pair_e[m], distant, distant | other, w) for w in wpairs]
        boots[m] = np.array(b)
        S = np.full((n, n), np.inf); S[iu] = pair_e[m]; S.T[iu] = pair_e[m]
        sens = np.array([np.mean(S[i, full_d[i]] < S[i, full_o[i]].min()) if full_d[i].any() else np.nan
                         for i in range(n)])
        rows.append({"benchmark": bench["name"], "method": m, "distant AUC": a,
                     "AUC CI low": np.percentile(b, 2.5), "AUC CI high": np.percentile(b, 97.5),
                     "sensitivity to 1st FP": float(np.nanmean(sens)),
                     "distant detected at E<1e-3 (%)": 100 * float(np.mean(pair_e[m][distant] < DETECT)),
                     "other-protein pairs E<1e-3": int((pair_e[m][other] < DETECT).sum())})
    main = pd.DataFrame(rows)
    diffs = []
    for a_, b_ in [("ESM3Di or jackhmmer", "ProstT5 or jackhmmer"),
                   ("ESM3Di", "ProstT5"),
                   ("ESM3Di or jackhmmer", "jackhmmer"),
                   ("ProstT5 or jackhmmer", "jackhmmer"),
                   ("ESM3Di or jackhmmer", "structure 3Di")]:
        d = boots[a_] - boots[b_]
        diffs.append({"benchmark": bench["name"], "comparison": f"{a_} - {b_}",
                      "difference": float(main.set_index('method').loc[a_, 'distant AUC']
                                          - main.set_index('method').loc[b_, 'distant AUC']),
                      "CI low": float(np.percentile(d, 2.5)), "CI high": float(np.percentile(d, 97.5))})
    return main, pd.DataFrame(diffs)


def main():
    WORK.mkdir(exist_ok=True)
    out = [evaluate(b()) for b in (flaviviridae, rhabdoviridae)]
    m = pd.concat([o[0] for o in out], ignore_index=True)
    d = pd.concat([o[1] for o in out], ignore_index=True)
    m.to_csv(HERE / "results/profile_union.csv", index=False)
    d.to_csv(HERE / "results/profile_union_differences.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + m.round(4).to_string(index=False))
    print("\n" + d.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

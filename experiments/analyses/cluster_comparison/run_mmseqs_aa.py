"""Cluster the same proteins on amino acids with MMseqs2 -- the baseline the whole experiment needs.

Why this exists. The first pass clustered structure-derived 3Di, ESM3Di 3Di and ProstT5 3Di, and compared the
predictors against the structures. It never clustered the amino acids. But the question the experiment is
meant to answer is not "how close is predicted 3Di to real 3Di" -- it is "is clustering in predicted-3Di space
worth it, at a scale where structures do not exist, compared with clustering the sequences for free". Without
an amino-acid arm that question cannot be answered at all, and an ARI of 0.51 cannot be called good or bad.

Fairness. The baseline is given MMseqs2's sensitive settings (-s 7.5, --max-seqs 1000), not its defaults. A
weak baseline would make the 3Di arms look better by construction, which is the one outcome that would make
this run worthless. Coverage, coverage mode and cluster mode are held identical to the Foldseek arms; the
E-value is swept over the same four values. Gap penalties are left at each tool's own default, because
MMseqs2's amino-acid defaults and Foldseek's 3Di defaults are not the same scale and forcing one onto the
other would be meaningless.

Output is named clust_<tag>_cluster.tsv in the shared work directory, which is the pattern compare_clusters.py
globs, so these arms join the comparison table automatically.
"""
import argparse, os, shutil, subprocess, sys, time
from pathlib import Path

WORK = Path(os.environ.get("CLUSTER_CMP_WORK", "/scratch/fweikert/cluster_cmp"))
# identical to the Foldseek arms, minus --alignment-type which has no amino-acid meaning
COMMON = ["-c", "0.8", "--cov-mode", "0", "--cluster-mode", "0", "--min-seq-id", "0.0"]
SENSITIVE = ["-s", "7.5", "--max-seqs", "1000"]
EVALUES = [1e-5, 1e-3, 1e-1, 1e+1]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout[-4000:] + "\n" + r.stderr[-4000:] + "\n")
        raise SystemExit(f"FAILED: {' '.join(str(c) for c in cmd)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mmseqs", default="mmseqs")
    a = ap.parse_args()

    exe = shutil.which(a.mmseqs)
    if not exe:
        raise SystemExit(f"mmseqs not on PATH ({a.mmseqs}) -- module load gcc/11.5.0 mmseqs2/18-8cc5c")
    fasta = WORK / "aa.fasta"
    if not fasta.exists():
        raise SystemExit(f"missing {fasta}")
    n_expected = sum(1 for line in open(fasta) if line.startswith(">"))
    log(f"mmseqs {exe}, {n_expected} proteins from {fasta}")

    db = WORK / "db_aa_mmseqs"
    if not Path(f"{db}.dbtype").exists():
        run([exe, "createdb", str(fasta), str(db)])
        log("built db_aa_mmseqs")

    for e in EVALUES:
        tag = f"mmseqs_e{e:g}"
        tsv = WORK / f"clust_{tag}_cluster.tsv"
        if tsv.exists():
            log(f"{tag}: already present, skipping")
            continue
        t0 = time.time()
        out, tmp = WORK / f"clust_{tag}_db", WORK / f"tmp_{tag}"
        run([exe, "cluster", str(db), str(out), str(tmp), "-e", str(e),
             "--threads", str(a.threads)] + COMMON + SENSITIVE)
        run([exe, "createtsv", str(db), str(db), str(out), str(tsv)])

        # compare_clusters.py raises if a single protein is absent from a partition, which would abort the
        # whole comparison at the very end. Catch it here, per run, while the context is still obvious.
        members = set()
        with open(tsv) as fh:
            for line in fh:
                members.add(line.rstrip("\n").split("\t")[1])
        if len(members) != n_expected:
            raise SystemExit(f"{tag}: partition covers {len(members)} of {n_expected} proteins")
        log(f"{tag}: clustered in {time.time()-t0:.0f}s, {len(members)} proteins covered")
        shutil.rmtree(tmp, ignore_errors=True)

    log("amino-acid clustering complete")


if __name__ == "__main__":
    main()

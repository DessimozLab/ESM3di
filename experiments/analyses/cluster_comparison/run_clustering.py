"""Cluster the same proteins twice -- on structure-derived 3Di and on ESM3Di-predicted 3Di -- and once more
on amino acids, with identical settings, then record the partitions.

ESM3Di's E-values are anti-conservative for its own output (the non-homologous background bitscore is inflated
2-7x relative to real 3Di, see ../composition_bias), so a single shared E-value threshold would not compare
like with like. The predicted-3Di side is therefore swept over several thresholds and the comparison reports
agreement as a function of threshold rather than at one arbitrary point.
"""
import argparse, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "state_prior_decoding"))
from prior_decoding import read_fasta, cache_probabilities, decode, write_fasta
from esm3di.inference.foldseek_db import write_foldseek_db

WORK = Path(os.environ.get("CLUSTER_CMP_WORK", "/scratch/fweikert/cluster_cmp"))
# The Hugging Face repo's `main` has moved past the revision the Zenodo deposit records as the published
# weights (b32e8d3), and resolving `main` picks up a snapshot that does not carry hf_compatible/. Pin the
# published revision explicitly: it is the one every other result in this project was produced with.
MODEL = Path("/scratch/fweikert/hf_cache/hub/models--cactuskid13--ESM3di_Small_MLM_3di/snapshots/"
             "b32e8d308efd435be015122d7a1ca8f2dc671e86/hf_compatible")
FOLDSEEK = ("/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/"
            "866b21b8980960999ad4b71443d8f6bd_/bin/foldseek")
# coverage and cluster mode are held fixed; only the E-value and the 3Di source vary
COMMON = ["-c", "0.8", "--cov-mode", "0", "--cluster-mode", "0", "--alignment-type", "2"]

PROSTT5_WEIGHTS = "/scratch/fweikert/data/prostt5_weights/prostt5-f16.gguf"

# The predicted-3Di arms are swept over the E-value because their non-homologous background is inflated
# relative to real 3Di (2-7x for ESM3Di, ../composition_bias), so Foldseek's E-values are anti-conservative
# for them and the default 1e+1 is far looser for a predictor than for the structures. The correct adjustment
# is a TIGHTER threshold; 1e+1 is kept as the naive setting a user would hit by default.
RUNS = [("reference", 1e-3, 10), ("reference", 1e-1, 10), ("reference", 1e+1, 10),
        ("esm3di", 1e-5, 10), ("esm3di", 1e-3, 10), ("esm3di", 1e-1, 10), ("esm3di", 1e+1, 10),
        ("esm3di", 1e-3, 12),
        ("prostt5", 1e-5, 10), ("prostt5", 1e-3, 10), ("prostt5", 1e-1, 10), ("prostt5", 1e+1, 10),
        # --- added after the first pass, to make every comparison a matched one ---------------------
        # The first pass compared esm3di at gap-open 12 against prostt5 at gap-open 10, which flatters
        # ESM3Di, and had no reference arm at 1e-5 to serve as the control for the 1e-5 predictions.
        # reference@go12 is the control that matters most: if merely perturbing the gap penalty on the
        # STRUCTURE-derived 3Di also moves the partition, then ESM3Di's go10->go12 gain is partly just
        # threshold perturbation rather than a real improvement.
        ("reference", 1e-5, 10), ("reference", 1e-3, 12),
        ("prostt5", 1e-3, 12),
        ("esm3di", 1e-5, 12), ("prostt5", 1e-5, 12),
        # --- third pass: the tight end -------------------------------------------------------------
        # At 0-20% identity -- the only regime either proposed pipeline operates in -- ESM3Di's purity
        # was still rising as the threshold tightened (0.469 at 1e-3/go10, 0.650 at 1e-5/go10, 0.712 at
        # 1e-5/go12), so 1e-5 was not the optimum, only the tightest setting tried. Purity is the metric
        # that decides whether a cluster can be given to a tree builder: a missed relative yields an
        # incomplete but correct tree, a foreign member yields a wrong one with nothing downstream to
        # reveal it. These runs find where purity stops improving, and what recovery it costs.
        ("esm3di", 1e-7, 12), ("esm3di", 1e-9, 12),
        ("prostt5", 1e-7, 12), ("prostt5", 1e-9, 12),
        ("reference", 1e-7, 10)]


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build_dbs(threads):
    aa = read_fasta(WORK / "aa.fasta")
    names = [n for n, _ in aa]
    log(f"{len(aa)} proteins")

    ref3di = dict(read_fasta(WORK / "ref3di.fasta"))
    if not (WORK / "db_ref.dbtype").exists():
        write_foldseek_db(aa, [(n, ref3di[n]) for n in names], str(WORK / "db_ref"))
        log("built db_ref (structure-derived 3Di)")

    if not (WORK / "esm3di.fasta").exists():
        log("ESM3Di inference ...")
        if not (MODEL / "adapter_config.json").exists():
            raise SystemExit(f"pinned model snapshot missing: {MODEL}")
        probs = cache_probabilities(aa, WORK / "esm3di_probabilities.npz", model=str(MODEL))
        write_fasta(list(decode(probs, 0.0).items()), WORK / "esm3di.fasta")
        log("ESM3Di inference done")
    esm = dict(read_fasta(WORK / "esm3di.fasta"))
    if not (WORK / "db_esm3di.dbtype").exists():
        write_foldseek_db(aa, [(n, esm[n]) for n in names], str(WORK / "db_esm3di"))
        log("built db_esm3di")

    # ProstT5: generated with Foldseek's own GGUF implementation, then rebuilt through the same
    # write_foldseek_db path as the others so the amino-acid track is identical across all three arms
    if not (WORK / "prostt5.fasta").exists():
        log("ProstT5 3Di generation ...")
        raw = WORK / "prostt5_raw"
        subprocess.run([FOLDSEEK, "createdb", str(WORK / "aa.fasta"), str(raw),
                        "--prostt5-model", PROSTT5_WEIGHTS, "--gpu", "1", "--threads", str(threads)],
                       check=True, capture_output=True)
        from prior_decoding import read_foldseek_ss
        got = read_foldseek_ss(str(raw))
        write_fasta([(n, got[n]) for n in names if n in got], WORK / "prostt5.fasta")
        log(f"ProstT5 done: {len(got)} entries")
    pro = dict(read_fasta(WORK / "prostt5.fasta"))
    missing = [n for n in names if n not in pro]
    if missing:
        raise SystemExit(f"ProstT5 3Di missing for {len(missing)} proteins, e.g. {missing[:3]}")
    if not (WORK / "db_prostt5.dbtype").exists():
        write_foldseek_db(aa, [(n, pro[n]) for n in names], str(WORK / "db_prostt5"))
        log("built db_prostt5")
    return len(aa)


def cluster(db, tag, evalue, gap_open, threads):
    out = WORK / f"clust_{tag}"
    tsv = Path(f"{out}_cluster.tsv")
    if tsv.exists():
        log(f"{tag}: already present, skipping")
        return tsv
    t0 = time.time()
    # `easy-cluster` would run createdb on its input and expects structure files; the modular `cluster`
    # command takes the existing database, which is what we need since the 3Di track is supplied directly
    subprocess.run([FOLDSEEK, "cluster", str(db), str(out) + "_db", str(WORK / f"tmp_{tag}"),
                    "--threads", str(threads), "-e", str(evalue),
                    "--gap-open", f"aa:{gap_open},nucl:{gap_open}"] + COMMON,
                   check=True, capture_output=True)
    subprocess.run([FOLDSEEK, "createtsv", str(db), str(db), str(out) + "_db", str(tsv)],
                   check=True, capture_output=True)
    log(f"{tag}: clustered in {time.time()-t0:.0f}s")
    return tsv


def identity_search(threads):
    """One prefiltered all-vs-all on the reference database, to give amino-acid identity per pair.
    Used to stratify clusters by how far inside the twilight zone they sit."""
    out = WORK / "ref_identity.tsv"
    if out.exists():
        return out
    t0 = time.time()
    subprocess.run([FOLDSEEK, "easy-search", str(WORK / "db_ref"), str(WORK / "db_ref"), str(out),
                    str(WORK / "tmp_identity"), "--threads", str(threads), "--alignment-type", "2",
                    # -e and --max-seqs are deliberately loose: a tight search would fail to detect exactly
                    # the deepest within-cluster pairs, biasing each cluster's median identity upward in the
                    # bins this analysis depends on
                    "-e", "10", "--max-seqs", "2000",
                    "--format-output", "query,target,fident"],
                   check=True, capture_output=True)
    log(f"identity search done in {time.time()-t0:.0f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    build_dbs(a.threads)
    dbs = {"reference": "db_ref", "esm3di": "db_esm3di", "prostt5": "db_prostt5"}
    for source, e, go in RUNS:
        cluster(WORK / dbs[source], f"{source}_e{e:g}_go{go}", e, go, a.threads)
    identity_search(a.threads)
    log("all clustering runs complete")


if __name__ == "__main__":
    main()

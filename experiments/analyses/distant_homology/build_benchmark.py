"""Assemble one distant-homologue benchmark across every labelled viral family, and run all searches.

Self-contained: the only project dependency is the installed `esm3di` package. Nothing is imported from
sibling analysis folders.

Benchmark set
-------------
Six families, 2,536 proteins. Labels never come from a sequence or structure search:

  Rhabdoviridae      578   N/P/M/G, checked by mononegavirus gene order
  Orthoherpesviridae 385   8 core genes, functional annotation only (gene order is rearranged)
  Picornaviridae     353   6 mature peptides, checked by polyprotein order
  Papillomaviridae   338   E1/E2/E6/E7/L1/L2, checked by genome order
  Paramyxoviridae    269   N/P/M/F, checked by gene order
  Flaviviridae       613   E/E1/E2 glycoproteins (AlphaFold2 models, not Viro3D)

The Viro3D selections in `inputs/` were produced by ../phylogeny/viro3d/prepare_viro3d.py and are carried
here as data so this benchmark is reproducible without rerunning that pipeline. They already carry the
amino-acid sequence of every protein.

Three of the six (Paramyxoviridae, Papillomaviridae, and Phenuiviridae which is not included) previously
failed a pre-registered go/no-go check because their genera are not divergent enough for structure-derived
3Di to be separable from the predictors. They are kept here deliberately: excluding them answers "is ESM3Di
good at hard distant homology" but biases any estimate of what it would do across the virosphere, where such
families are present. Results must therefore always be read per family and per protein; a pooled number would
reflect the family mix rather than the method.

Structure-derived 3Di comes from deposited Foldseek databases, so no structures are downloaded:
  Viro3D       Zenodo 10.5281/zenodo.15622906, foldseekViro3D.tar.gz (85,162 entries, CF- = ColabFold)
  Flaviviridae the AlphaFold2 database built by ../phylogeny/flaviviridae
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import pandas as pd

from esm3di.inference.foldseek_db import write_foldseek_db
from esm3di.inference.predictor import ESM3DiPredictor

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
WORK = Path("/scratch/fweikert/distant_homology")

FOLDSEEK = ("/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/"
            "866b21b8980960999ad4b71443d8f6bd_/bin/foldseek")
PROSTT5_WEIGHTS = "/scratch/fweikert/data/prostt5_weights/prostt5-f16.gguf"
MMSEQS = "source /etc/profile.d/modules.sh; module load gcc/11.5.0 mmseqs2/18-8cc5c"

VIRO3D_DB = Path("/scratch/fweikert/cluster_cmp/download/foldseekViro3D/viro3d")
FLAVI_DB = Path("/scratch/fweikert/data/bfvd_overlap/3di/af2")
FLAVI_FASTA = {"E0": HERE.parent / "phylogeny/flaviviridae/inputs/refolded_fullglyco_E_aa.fas",
               "E1": HERE.parent / "phylogeny/flaviviridae/inputs/refolded_fullglyco_E1_aa.fas",
               "E2": HERE.parent / "phylogeny/flaviviridae/inputs/refolded_fullglyco_E2_aa.fas"}

VIRO3D_SELECTIONS = {"selection_mononegavirales.csv": ("Rhabdoviridae", "Paramyxoviridae"),
                     "selection_orthoherpesviridae.csv": ("Orthoherpesviridae",),
                     "selection_papillomaviridae.csv": ("Papillomaviridae",),
                     "selection_picornaviridae.csv": ("Picornaviridae",)}

ALN = "query,target,fident,alnlen,qstart,qend,tstart,tend,qlen,tlen,evalue,bits"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------------------------------
# small FASTA / Foldseek helpers, kept local so this file has no cross-folder imports
# --------------------------------------------------------------------------------------------------
def read_fasta(path):
    records, name, parts = [], None, []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(parts)))
            name, parts = line[1:].split()[0], []
        elif line:
            parts.append(line)
    if name is not None:
        records.append((name, "".join(parts)))
    return records


def write_fasta(records, path):
    with open(path, "w") as fh:
        for name, seq in records:
            fh.write(f">{name}\n{seq}\n")


def read_foldseek_aa(prefix):
    """{entry name: amino-acid sequence} from a Foldseek structure database.

    Taken from the database rather than from the metadata so that it is the sequence the model was actually
    built on; metadata sequences occasionally disagree in length with the deposited structure.
    """
    prefix = str(prefix)
    names = dict(line.split("\t")[:2] for line in open(f"{prefix}.lookup"))
    data = Path(prefix).read_bytes()
    out = {}
    for line in open(f"{prefix}.index"):
        key, offset, length = line.split()[:3]
        out[names[key]] = data[int(offset):int(offset) + int(length)].rstrip(b"\x00\n").decode().upper()
    return out


def read_foldseek_ss(prefix):
    """{entry name: 3Di string} from `prefix`_ss, keyed by the names in `prefix`.lookup."""
    prefix = str(prefix)
    names = dict(line.split("\t")[:2] for line in open(f"{prefix}.lookup"))
    data = Path(f"{prefix}_ss").read_bytes()
    out = {}
    for line in open(f"{prefix}_ss.index"):
        key, offset, length = line.split()[:3]
        out[names[key]] = data[int(offset):int(offset) + int(length)].rstrip(b"\x00\n").decode().upper()
    return out


# --------------------------------------------------------------------------------------------------
# benchmark set
# --------------------------------------------------------------------------------------------------
def fetch_colabfold(ids):
    """ColabFold 3Di for `ids`, from the Viro3D per-structure endpoint, cached under WORK/pdb."""
    pdb = WORK / "pdb"
    pdb.mkdir(parents=True, exist_ok=True)
    todo = [i for i in ids if not (pdb / f"{i}.pdb").exists()]
    if todo:
        log(f"  fetching {len(todo)} ColabFold models absent from the deposited database")
        for n, vid in enumerate(todo, 1):
            subprocess.run(["curl", "-sS", "-f", "--max-time", "60", "-o", str(pdb / f"{vid}.pdb"),
                            f"https://viro3d.cvr.gla.ac.uk/api/pdb/CF-{vid}_relaxed.pdb"], check=False)
            if n % 50 == 0:
                log(f"    {n}/{len(todo)}")
    have = [i for i in ids if (pdb / f"{i}.pdb").exists() and (pdb / f"{i}.pdb").stat().st_size > 0]
    if not have:
        return {}, {}
    db = WORK / "fetched_db"
    if not Path(f"{db}.dbtype").exists():
        subprocess.run([FOLDSEEK, "createdb", *[str(pdb / f"{i}.pdb") for i in have], str(db)],
                       check=True, capture_output=True)
    strip = lambda d: {k.removesuffix(".pdb"): v for k, v in d.items()}
    return strip(read_foldseek_aa(db)), strip(read_foldseek_ss(db))


def viro3d_families():
    """One row per protein: id, family, group (genus), protein class, sequence, reference 3Di."""
    name = lambda k: k[len("CF-"):-len("_relaxed")]
    cf3 = {name(k): v for k, v in read_foldseek_ss(VIRO3D_DB).items() if k.startswith("CF-")}
    cfaa = {name(k): v for k, v in read_foldseek_aa(VIRO3D_DB).items() if k.startswith("CF-")}
    log(f"Viro3D reference: {len(cf3)} ColabFold entries")

    frames = []
    for filename, families in VIRO3D_SELECTIONS.items():
        d = pd.read_csv(INPUTS / filename)
        d = d[d["ICTV Family"].isin(families)]
        frames.append(d)
    sel = pd.concat(frames, ignore_index=True)

    sel = sel.rename(columns={"Viro3D ID": "id", "ICTV Family": "family", "ICTV Genus": "group",
                              "Protein Sequence": "sequence"})
    sel["sequence"] = sel["id"].map(cfaa).fillna(sel["sequence"])
    sel["ref3di"] = sel["id"].map(cf3)
    # The deposited database substitutes ESMFold models for ~6,000 of the 85,162 entries even where a good
    # ColabFold model exists, and the loss is badly non-random (papillomavirus E1 loses 58 of 60). Those
    # ColabFold models are still served individually, so fetch just the ones we need rather than accept a
    # distorted set. ESMFold 3Di is never substituted: it reaches pLDDT >= 0.7 on under 1.2% of residues
    # for viral proteins (../esmfold_check).
    missing = list(sel.loc[sel["ref3di"].isna(), "id"])
    if missing:
        extra_aa, extra_3di = fetch_colabfold(missing)
        sel["sequence"] = sel["sequence"].where(~sel["id"].isin(extra_aa), sel["id"].map(extra_aa))
        sel["ref3di"] = sel["ref3di"].fillna(sel["id"].map(extra_3di))
    bad = sel["ref3di"].isna()
    if bad.any():
        log(f"  dropping {int(bad.sum())} proteins whose ColabFold model could not be retrieved")
        sel = sel[~bad]
    mismatch = sel["sequence"].str.len() != sel["ref3di"].str.len()
    if mismatch.any():
        log(f"  dropping {int(mismatch.sum())} proteins whose sequence and 3Di lengths disagree")
        sel = sel[~mismatch]
    return sel[["id", "family", "group", "protein", "sequence", "ref3di"]]


def flaviviridae():
    """E/E1/E2 glycoproteins. The six-letter tip label is <protein code><4-letter viral group>."""
    ref = {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss(FLAVI_DB).items()}
    rows = []
    for protein, path in FLAVI_FASTA.items():
        for name, seq in read_fasta(path):
            tip = name.removesuffix(".pdb")
            group = tip[:4]                                # e.g. FJMB, HPHV, PLPV
            # unassigned viral groups are written with "UN" at positions 2:4 of the tip and are excluded,
            # as in ../phylogeny/flaviviridae
            if tip[2:4] == "UN" or tip not in ref or len(ref[tip]) != len(seq):
                continue
            rows.append({"id": tip, "family": "Flaviviridae", "group": f"{protein}{group}",
                         "protein": protein, "sequence": seq, "ref3di": ref[tip]})
    return pd.DataFrame(rows)


def build_set():
    sel = pd.concat([viro3d_families(), flaviviridae()], ignore_index=True)
    sel = sel.drop_duplicates("id").sort_values(["family", "protein", "id"]).reset_index(drop=True)
    WORK.mkdir(parents=True, exist_ok=True)
    sel.to_csv(WORK / "benchmark_set.csv", index=False)
    log(f"benchmark set: {len(sel)} proteins")
    for fam, d in sel.groupby("family"):
        log(f"   {fam:20s} {len(d):4d} proteins, {d['group'].nunique():3d} groups, "
            f"proteins {sorted(d['protein'].unique())}")
    return sel


# --------------------------------------------------------------------------------------------------
# 3Di prediction and searches
# --------------------------------------------------------------------------------------------------
def predict_esm3di(sel, batch_size=8):
    out = WORK / "esm3di.fasta"
    if out.exists():
        return dict(read_fasta(out))
    log("ESM3Di inference (package default weights) ...")
    predictor = ESM3DiPredictor()                      # resolves the released model through the package
    preds = predictor.predict_batch(list(sel["sequence"]), batch_size=batch_size)
    write_fasta(list(zip(sel["id"], preds)), out)
    log(f"ESM3Di done: {len(preds)} proteins")
    return dict(read_fasta(out))


def predict_prostt5(sel):
    out = WORK / "prostt5.fasta"
    if out.exists():
        return dict(read_fasta(out))
    log("ProstT5 3Di ...")
    write_fasta(list(zip(sel["id"], sel["sequence"])), WORK / "all_aa.fasta")
    raw = WORK / "prostt5_raw"
    subprocess.run([FOLDSEEK, "createdb", str(WORK / "all_aa.fasta"), str(raw),
                    "--prostt5-model", PROSTT5_WEIGHTS, "--gpu", "1"], check=True, capture_output=True)
    write_fasta(list(read_foldseek_ss(raw).items()), out)
    log("ProstT5 done")
    return dict(read_fasta(out))


def searches(family, d, three_di, threads):
    """All-vs-all for each 3Di source plus MMseqs2 on the sequences, for one family."""
    fam_dir = WORK / family.lower()
    fam_dir.mkdir(parents=True, exist_ok=True)
    aa = list(zip(d["id"], d["sequence"]))
    fasta = fam_dir / "aa.fasta"
    if not fasta.exists():
        write_fasta(aa, fasta)

    for method, source in three_di.items():
        tsv = fam_dir / f"{method}.tsv"
        if tsv.exists():
            continue
        db = fam_dir / f"db_{method}"
        if not Path(f"{db}.dbtype").exists():
            write_foldseek_db(aa, [(i, source[i]) for i in d["id"]], str(db))
        subprocess.run([FOLDSEEK, "easy-search", str(db), str(db), str(tsv), str(fam_dir / f"tmp_{method}"),
                        "--threads", str(threads), "--exhaustive-search", "--alignment-type", "2",
                        "-e", "inf", "--format-output", ALN], check=True, capture_output=True)
        log(f"  {family}/{method}: {tsv.stat().st_size/1e6:.0f} MB")

    tsv = fam_dir / "MMseqs2.tsv"
    if not tsv.exists():
        subprocess.run(["bash", "-c",
                        f"{MMSEQS}; mmseqs easy-search {fasta} {fasta} {tsv} {fam_dir}/tmp_mmseqs "
                        f"--prefilter-mode 2 -e inf --max-seqs 10000 --threads {threads} --format-output {ALN}"],
                       check=True, capture_output=True)
        log(f"  {family}/MMseqs2: {tsv.stat().st_size/1e6:.0f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=8)
    a = ap.parse_args()

    sel = build_set()
    esm = predict_esm3di(sel, a.batch_size)
    pro = predict_prostt5(sel)
    ref = dict(zip(sel["id"], sel["ref3di"]))
    for name, source in (("ESM3Di", esm), ("ProstT5", pro)):
        missing = [i for i in sel["id"] if i not in source or len(source[i]) != len(ref[i])]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} proteins missing or length-mismatched, e.g. {missing[:3]}")

    for family, d in sel.groupby("family"):
        log(f"{family}: searching {len(d)} proteins")
        searches(family, d, {"ColabFold": ref, "ESM3Di": esm, "ProstT5": pro}, a.threads)
    log("all searches complete")


if __name__ == "__main__":
    main()

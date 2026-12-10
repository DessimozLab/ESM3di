"""Inputs for the Viro3D distant-homologue benchmarks (rhabdoviridae_distant_homologs.ipynb,
picornaviridae_distant_homologs.ipynb) and the go/no-go screen of the other families (go_no_go.py).

Viro3D (Litvin et al. 2025, Mol Syst Biol, doi:10.1038/s44320-025-00147-9; Zenodo 10.5281/zenodo.15622906):
ColabFold models of the proteins of one exemplar virus per ICTV species. All outputs under WORK (not tracked).

1. Metadata (Zenodo viro3d_metadata.tar.gz, expected under WORK/download/meta). Proteins are labelled from the
   GenBank product names and checked with a criterion independent of sequence or structure similarity:
   - Rhabdoviridae N, P, M, G and Paramyxoviridae N, P, M, F: the labelled genes of a species must follow the
     conserved mononegavirus gene order (N < P < M < G/F on one segment). Excluded: non-structural glycoproteins
     (GNS), attachment proteins, hypothetical/putative products, L (mostly split into regions in Viro3D).
   - Phenuiviridae N (S segment), glycoprotein precursor GPC (M segment) and the three Pfam-annotated regions of
     L (L segment: RdRp domain PF04196, N-terminal endonuclease PF15518, DUF3770 PF12603): N, GPC and L must lie
     on three different segments. Excluded: non-structural proteins (NSs, NSm, not homologous across genera) and
     hypothetical/putative products. The L regions are labelled by Pfam (a sequence profile), so for them the
     label favours sequence methods; they serve mainly as negatives of varied length.
   - Picornaviridae VP1, 2B, 2C, 3A, 3C and 3D: mature peptides of the polyprotein (GenBank mat_peptide
     names), one genome record per species (the one with most labelled peptides), in polyprotein order
     (VP1 < 2B < 2C < 3A < 3C < 3D). Excluded: VP2-VP4 (VP2 and VP3 share the jelly-roll fold of VP1, VP4 is
     tiny), 2A (not homologous across genera), 3B/VPg (about 22 residues), L (only in some genera).
   Species with two proteins of one label are dropped; ColabFold pLDDT >= 50.
2. ColabFold models of the selected proteins, one file each from the Viro3D server.
   - Papillomaviridae E1/E2/E6/E7/L1/L2 (Monodnaviria) in the conserved genome order E6 < E7 < E1 < E2 < L2 < L1
     on one strand, and Orthoherpesviridae core genes (Duplodnaviria: major capsid protein, DNA polymerase
     catalytic subunit, capsid portal protein, capsid maturation protease, glycoprotein B, small capsid
     protein, uracil-DNA glycosylase, dUTPase). Herpesvirus gene order is rearranged between subfamilies, so
     those labels rest on functional annotation alone, which is homology-derived - weaker than the positional
     checks used elsewhere, and the reason Papillomaviridae was the intended primary of the two.
3. Go/no-go per family on ColabFold 3Di (go_no_go.py): Rhabdoviridae, Picornaviridae and Orthoherpesviridae
   passed; Paramyxoviridae, Phenuiviridae and Papillomaviridae failed (see README), so only the ColabFold
   search is run for those.
4. For the families that passed: 3Di from ESM3Di (released model) and ProstT5 (foldseek createdb
   --prostt5-model), Foldseek all-vs-all (--exhaustive-search --alignment-type 2 -e inf) on ColabFold, ESM3Di
   and ProstT5 3Di, and MMseqs2 (--prefilter-mode 2 -e inf) on the sequences of the models.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path("/scratch/fweikert/viro3d")
META = WORK / "download" / "meta" / "viro3d_metadata"
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "experiments" / "analyses" / "state_prior_decoding"))
from prior_decoding import cache_probabilities, decode, read_foldseek_ss, write_fasta  # noqa: E402

from esm3di.inference.foldseek_db import write_foldseek_db  # noqa: E402

FS = "/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/866b21b8980960999ad4b71443d8f6bd_/bin/foldseek"
FSP = "/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/0cd75e7d8122fa4f00113ee5c2066cc5_/bin/foldseek"
PROSTT5_WEIGHTS = "/scratch/fweikert/data/prostt5_weights"
MMSEQS_SETUP = "source /etc/profile.d/modules.sh; module load gcc/11.5.0 mmseqs2/18-8cc5c"
FMT = "query,target,fident,alnlen,qstart,qend,tstart,tend,qlen,tlen,evalue,bits"
SEARCH = ["--threads", "16", "--exhaustive-search", "--alignment-type", "2", "-e", "inf", "--format-output", FMT]
COLUMNS = ["Viro3D ID", "ICTV Family", "ICTV Genus", "ICTV Species", "protein", "Viro3D Name", "Protein Length",
           "ColabFold pLDDT", "ColabFold median MSA depth", "Protein Sequence"]
# family -> (selection file, run directory)
FAMILIES = {"Rhabdoviridae": (WORK / "selection.csv", WORK / "rhabdo"),
            "Phenuiviridae": (WORK / "selection_phenuiviridae.csv", WORK / "phenui"),
            "Picornaviridae": (WORK / "selection_picornaviridae.csv", WORK / "picorna"),
            "Papillomaviridae": (WORK / "selection_papillomaviridae.csv", WORK / "papillo"),
            "Orthoherpesviridae": (WORK / "selection_orthoherpesviridae.csv", WORK / "orthohe")}


def run(*args, binary=FS):
    subprocess.run([binary, *map(str, args)], check=True, capture_output=True)


def metadata():
    proteins = pd.read_csv(META / "Viro3D_proteins_list.csv", low_memory=False)
    viruses = pd.read_csv(META / "Viro3D_viruses_list_with_coverage.csv", low_memory=False)
    return proteins.merge(viruses[["ICTV Sort", "ICTV Family", "ICTV Genus"]], on="ICTV Sort", how="left")


def select_mononegavirales(p):
    """Rhabdoviridae N, P, M, G and Paramyxoviridae N, P, M, F, checked by gene order (selection.csv)."""
    p = p[(p["Peptide Category"] == "protein") & p["ICTV Family"].isin(["Rhabdoviridae", "Paramyxoviridae"])].copy()
    name = p["Viro3D Name"].str.lower()
    exclude = r"non-structural|nonstructural|gene: gns|attachment|gene: hn;|gene: h;|hypothetical|putative|gene: g; product: g protein$"
    rules = {"P": r"phosphoprotein|polymerase-associated|gene: p;", "N": r"nucleoprotein|nucleocapsid|gene: n;",
             "M": r"matrix|gene: m;", "F": r"fusion|gene: f;", "G": r"glycoprotein|gene: g;"}

    def assign(s, family):
        if re.search(exclude, s):
            return None
        hits = [k for k, r in rules.items() if re.search(r, s)]
        hits = [h for h in hits if h != ("G" if family == "Paramyxoviridae" else "F")]
        return hits[0] if len(hits) == 1 else None

    p["protein"] = [assign(s, f) for s, f in zip(name, p["ICTV Family"])]
    p = p.dropna(subset=["protein"])
    coord = p["GenBank Genome Coordinates"].astype(str)
    p["start"] = coord.map(lambda c: int(re.findall(r"\d+", c)[0]) if re.findall(r"\d+", c) else np.nan)
    p["strand"] = coord.str.extract(r"\(([+-])\)")[0]
    order = {"N": 0, "P": 1, "M": 2, "G": 3, "F": 3}
    keep = []
    for _, block in p.groupby("ICTV Species"):
        if block["protein"].duplicated().any():
            continue
        if block["GenBank Genome Accession"].nunique() == 1 and block["strand"].nunique() == 1 and len(block) > 1:
            b = block.sort_values("start", ascending=block["strand"].iloc[0] == "+")
            if list(b["protein"].map(order)) != sorted(b["protein"].map(order)):
                continue
        keep.append(block)
    sel = pd.concat(keep)
    sel = sel[sel["ColabFold pLDDT"] >= 50]
    sel[COLUMNS].to_csv(WORK / "selection.csv", index=False)
    return sel


def select_phenuiviridae(p):
    """Phenuiviridae N, GPC and the three L regions, on three different segments (selection_phenuiviridae.csv)."""
    s = p[p["ICTV Family"] == "Phenuiviridae"].copy()
    name = s["Viro3D Name"].str.replace(r"^(Gene: [^;]*; )?Product: ", "", regex=True).str.lower()

    def assign(n, category):
        if category == "region":
            for pfam, label in (("pfam04196", "L-RdRp"), ("pfam15518", "L-endo"), ("pfam12603", "L-DUF3770")):
                if pfam in n:
                    return label
            return None
        if category != "protein" or re.search(r"putative|hypothetical|non.?struct|nss|^ns|orf", n):
            return None
        if re.search(r"nucleo|^n$|^n protein|^np protein|capsid", n):
            return "N"
        if re.search(r"glycoprotein|^polyprotein|^m protein|g1g2|gene: polyprotein", n):
            return "GPC"
        return None

    s["protein"] = [assign(a, b) for a, b in zip(name, s["Peptide Category"])]
    s = s.dropna(subset=["protein"])
    segment_of = {"N": "S", "GPC": "M", "L-RdRp": "L", "L-endo": "L", "L-DUF3770": "L"}
    keep = []
    for _, block in s.groupby("ICTV Species"):
        if block["protein"].duplicated().any():
            continue
        accessions = block.groupby(block["protein"].map(segment_of))["GenBank Genome Accession"].agg(set)
        flat = [a for group in accessions for a in group]
        if len(accessions) > 1 and len(flat) != len(set(flat)):     # two segment kinds on one accession
            continue
        keep.append(block)
    sel = pd.concat(keep)
    sel = sel[sel["ColabFold pLDDT"] >= 50]
    sel[COLUMNS].to_csv(WORK / "selection_phenuiviridae.csv", index=False)
    return sel


def select_picornaviridae(p):
    """Picornaviridae VP1, 2B, 2C, 3A, 3C, 3D mature peptides in polyprotein order (selection_picornaviridae.csv)."""
    s = p[(p["ICTV Family"] == "Picornaviridae") & (p["Peptide Category"] == "peptide")].copy()
    name = s["Viro3D Name"].str.replace(r"^(Gene: [^;]*; )?Product: ", "", regex=True).str.lower().str.strip()

    def assign(x):
        x = re.sub(r"^(capsid protein |protein |nonstructural protein |non-structural protein )", "", x)
        x = re.sub(r" protein$| \(.*\)$| capsid protein$", "", x)
        return {"vp1": "VP1", "1d": "VP1", "2b": "2B", "2c": "2C", "3a": "3A", "3c": "3C", "3d": "3D"}.get(x)

    s["protein"] = name.map(assign)
    s = s.dropna(subset=["protein"])
    s["start"] = s["GenBank Genome Coordinates"].astype(str).map(lambda c: int(re.findall(r"\d+", c)[0]))
    order = {"VP1": 0, "2B": 1, "2C": 2, "3A": 3, "3C": 4, "3D": 5}
    keep = []
    for _, block in s.groupby("ICTV Species"):
        record = block.groupby("GenBank Genome Accession")["protein"].nunique().idxmax()
        block = block[block["GenBank Genome Accession"] == record]
        if block["protein"].duplicated().any():
            continue
        block = block.sort_values("start")
        if list(block["protein"].map(order)) != sorted(block["protein"].map(order)):
            continue
        keep.append(block)
    sel = pd.concat(keep)
    sel = sel[sel["ColabFold pLDDT"] >= 50]
    sel[COLUMNS].to_csv(WORK / "selection_picornaviridae.csv", index=False)
    return sel


def fetch_models(ids):
    (WORK / "pdb").mkdir(exist_ok=True)
    for vid in ids:
        out = WORK / "pdb" / f"{vid}.pdb"
        if not out.exists():
            subprocess.run(["curl", "-s", "-f", "-o", str(out), f"https://viro3d.cvr.gla.ac.uk/api/pdb/CF-{vid}_relaxed.pdb"],
                           check=True)


def colabfold_db(prefix, ids):
    """Foldseek database of the ColabFold models of `ids`; returns ({id: sequence}, {id: 3Di})."""
    if not Path(f"{prefix}.dbtype").exists():
        prefix.parent.mkdir(parents=True, exist_ok=True)
        run("createdb", *[WORK / "pdb" / f"{i}.pdb" for i in ids], prefix, "--threads", 16)
    names = dict(line.split("\t")[:2] for line in open(f"{prefix}.lookup"))
    data = Path(str(prefix)).read_bytes()
    aa = {}
    for line in open(f"{prefix}.index"):
        key, offset, length = line.split()[:3]
        aa[names[key].removesuffix(".pdb")] = data[int(offset):int(offset) + int(length)].rstrip(b"\x00\n").decode()
    return aa, {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss(prefix).items()}


def searches(family, ids, aa, colabfold_3di):
    """ESM3Di, ProstT5, ColabFold 3Di and MMseqs2 all-vs-all of one family."""
    run_dir = FAMILIES[family][1]
    tag = run_dir.name
    records = [(i, aa[i]) for i in ids]          # sequences of the models
    fasta = WORK / f"{tag}_aa.fasta"
    write_fasta(records, fasta)
    esm3di = decode(cache_probabilities(records, WORK / f"{tag}_esm3di_probabilities.npz"), 0.0)
    for name, three_di in (("ColabFold", colabfold_3di), ("ESM3Di", esm3di)):
        d = run_dir / name
        if not (d / "allvall.tsv").exists():
            d.mkdir(parents=True, exist_ok=True)
            write_foldseek_db(records, [(i, three_di[i]) for i in ids], str(d / "db"))
            run("easy-search", d / "db", d / "db", d / "allvall.tsv", d / "tmp", *SEARCH)
    d = run_dir / "ProstT5"
    if not (d / "allvall.tsv").exists():
        d.mkdir(parents=True, exist_ok=True)
        run("createdb", fasta, d / "db", "--prostt5-model", PROSTT5_WEIGHTS, "--gpu", 1, binary=FSP)
        run("easy-search", d / "db", d / "db", d / "allvall.tsv", d / "tmp", *SEARCH)
    d = run_dir / "MMseqs2"
    if not (d / "allvall.tsv").exists():
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["bash", "-c", f"{MMSEQS_SETUP}; mmseqs easy-search {fasta} {fasta} {d / 'allvall.tsv'} {d / 'tmp'} "
                        f"--prefilter-mode 2 -e inf --max-seqs 10000 --threads 16 --format-output {FMT}"],
                       check=True, capture_output=True)


def main():
    p = metadata()
    mononeg = select_mononegavirales(p)
    phenui = select_phenuiviridae(p)
    picorna = select_picornaviridae(p)
    for sel in (mononeg, phenui, picorna):
        print(sel.groupby(["ICTV Family", "protein"]).agg(n=("Viro3D ID", "size"), genera=("ICTV Genus", "nunique"),
              length=("Protein Length", "median"), plddt=("ColabFold pLDDT", "median")).round(1).to_string())
    fetch_models(list(mononeg["Viro3D ID"]) + list(phenui["Viro3D ID"]) + list(picorna["Viro3D ID"]))

    # ColabFold 3Di all-vs-all for the go/no-go check: both mononegavirus families in one search
    mononeg_aa, mononeg_3di = colabfold_db(WORK / "colabfold" / "db", list(mononeg["Viro3D ID"]))
    if not (WORK / "colabfold" / "allvall.tsv").exists():
        run("easy-search", WORK / "colabfold" / "db", WORK / "colabfold" / "db", WORK / "colabfold" / "allvall.tsv",
            WORK / "colabfold" / "tmp", *SEARCH)
    phenui_aa, phenui_3di = colabfold_db(WORK / "phenui" / "colabfold_models" / "db", list(phenui["Viro3D ID"]))

    phenui_ids = list(phenui["Viro3D ID"])
    d = WORK / "phenui" / "ColabFold"            # go/no-go search of the Phenuiviridae
    if not (d / "allvall.tsv").exists():
        d.mkdir(parents=True, exist_ok=True)
        write_foldseek_db([(i, phenui_aa[i]) for i in phenui_ids], [(i, phenui_3di[i]) for i in phenui_ids], str(d / "db"))
        run("easy-search", d / "db", d / "db", d / "allvall.tsv", d / "tmp", *SEARCH)

    # families that passed the go/no-go check: all four methods
    rhabdo_ids = list(mononeg.loc[mononeg["ICTV Family"] == "Rhabdoviridae", "Viro3D ID"])
    searches("Rhabdoviridae", rhabdo_ids, mononeg_aa, mononeg_3di)
    picorna_ids = list(picorna["Viro3D ID"])
    picorna_aa, picorna_3di = colabfold_db(WORK / "picorna" / "colabfold_models" / "db", picorna_ids)
    searches("Picornaviridae", picorna_ids, picorna_aa, picorna_3di)


if __name__ == "__main__":
    main()

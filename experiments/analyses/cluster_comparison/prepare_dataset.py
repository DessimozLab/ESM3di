"""Build the protein set for the clustering comparison.

Viro3D (Litvin et al. 2025; Zenodo 10.5281/zenodo.15622906) gives 85,162 viral proteins with ColabFold models,
their sequences, and a prebuilt Foldseek database carrying the structure-derived 3Di. That makes it possible to
cluster the same proteins twice -- once on the structures' own 3Di, once on ESM3Di's prediction -- and compare
the two partitions directly.

Filters: `Peptide Category == protein` (regions and peptides are fragments of larger entries and would confound
cluster membership), ColabFold pLDDT >= 50 (the convention used by the distant-homologue benchmarks), and
length 30-2000.
"""
import argparse, csv, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "state_prior_decoding"))
from prior_decoding import read_foldseek_ss, write_fasta

META = Path("/scratch/fweikert/viro3d/download/meta/viro3d_metadata/Viro3D_proteins_list.csv")
WORK = Path(os.environ.get("CLUSTER_CMP_WORK", "/scratch/fweikert/cluster_cmp"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--foldseek-db", required=True, help="prefix of the Viro3D Foldseek database")
    ap.add_argument("--min-plddt", type=float, default=50.0)
    ap.add_argument("--min-len", type=int, default=30)
    ap.add_argument("--max-len", type=int, default=2000)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    three = read_foldseek_ss(a.foldseek_db)
    print(f"reference 3Di entries in the Foldseek database: {len(three)}", flush=True)
    ex = next(iter(three))
    print(f"  example key: {ex!r}")

    # the database may name entries CF-<id>_relaxed.pdb or similar; index by every plausible spelling
    def keys_for(name):
        yield name
        yield f"CF-{name}_relaxed.pdb"
        yield f"CF-{name}_relaxed"
        yield f"CF-{name}"
        yield f"{name}.pdb"

    rows, aa, ref = [], [], []
    stats = {"total": 0, "category": 0, "plddt": 0, "length": 0, "no structure": 0, "length mismatch": 0}
    for r in csv.DictReader(open(META)):
        stats["total"] += 1
        if r["Peptide Category"] != "protein":
            stats["category"] += 1; continue
        try:
            plddt = float(r["ColabFold pLDDT"])
        except (TypeError, ValueError):
            stats["plddt"] += 1; continue
        if plddt < a.min_plddt:
            stats["plddt"] += 1; continue
        seq = (r["Protein Sequence"] or "").strip()
        if not (a.min_len <= len(seq) <= a.max_len):
            stats["length"] += 1; continue
        vid = r["Viro3D ID"]
        hit = next((k for k in keys_for(vid) if k in three), None)
        if hit is None:
            stats["no structure"] += 1; continue
        if len(three[hit]) != len(seq):
            stats["length mismatch"] += 1; continue
        rows.append({"id": vid, "species": r["ICTV Species"], "length": len(seq), "plddt": plddt,
                     "msa_depth": r["ColabFold median MSA depth"], "name": r["Viro3D Name"]})
        aa.append((vid, seq))
        ref.append((vid, three[hit]))

    print("\nselection:")
    for k, v in stats.items():
        print(f"  {k:16s} {v}")
    print(f"  KEPT             {len(rows)}")
    if not rows:
        raise SystemExit("no proteins selected -- the identifier mapping is wrong, inspect the example key above")

    write_fasta(aa, WORK / "aa.fasta")
    write_fasta(ref, WORK / "ref3di.fasta")
    with open(WORK / "selection.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {WORK}/aa.fasta, ref3di.fasta, selection.csv")


if __name__ == "__main__":
    main()

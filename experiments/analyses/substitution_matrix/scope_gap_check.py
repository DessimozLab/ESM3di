"""Regression guard for the proposed `--gap-open 12` default.

The gap-penalty sweep showed that raising gap-open sharply reduces ESM3Di's spurious cross-protein hits in
the viral-family benchmarks at almost no sensitivity cost. Those families are three eukaryotic virus clades.
Before changing a documented default, check the general structural-recognition benchmark: the SCOPe40 viral
subset, family / superfamily / fold sensitivity up to the first false positive. Foldseek on the experimental
structures is swept too, as the control that separates a penalty effect from an ESM3Di-specific one.
"""
import subprocess, sys
from pathlib import Path
import pandas as pd

ANALYSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
import evaluate_searches as ev
from prior_decoding import cache_probabilities, decode, read_fasta
from esm3di.inference.foldseek_db import write_foldseek_db

HERE = Path(__file__).resolve().parent
WORK = Path("/scratch/fweikert/scope_gap"); WORK.mkdir(exist_ok=True)
GAP_OPENS = [10, 12, 14]


def search(query_db, target_db, run_dir, gap_open):
    out = run_dir / f"aln_go{gap_open}.tsv"
    if not out.exists():
        run_dir.mkdir(parents=True, exist_ok=True)
        ev.run("search", "--exhaustive-search", "-e", "INF", "--threads", ev.THREADS,
               "--gap-open", f"aa:{gap_open},nucl:{gap_open}",
               query_db, target_db, run_dir / f"aln_go{gap_open}", run_dir / f"tmp{gap_open}")
        ev.run("convertalis", "--format-output", "query,target", query_db, target_db,
               run_dir / f"aln_go{gap_open}", out)
    return out


def main():
    classes = ev.scope_classes()
    aa = read_fasta(ev.WORK / "scope_subset_aa.fasta")
    print(f"SCOPe viral subset: {len(aa)} domains", flush=True)

    # ESM3Di 3Di for the subset (the cached probabilities were lost to scratch cleanup)
    probs = cache_probabilities(aa, WORK / "scope_probabilities.npz")
    three_di = decode(probs, 0.0)
    db = WORK / "esm3di_db"
    if not Path(str(db) + ".dbtype").exists():
        write_foldseek_db(aa, [(n, three_di[n]) for n, _ in aa], str(db))
    structures = ev.scope_subset_db(ev.SCOPE / "foldseek" / "scope40_viral", "structures")

    rows = []
    for name, qdb, tdb in (("ESM3Di", db, db), ("Foldseek (structures)", structures, structures)):
        for go in GAP_OPENS:
            tsv = search(qdb, tdb, WORK / name.split()[0].lower(), go)
            r = {"method": name, "gap open": go, **ev.scope_sensitivity(tsv, classes)}
            rows.append(r)
            print(f"  {name:22s} gap-open {go:2d}  "
                  f"family {r['SCOPe family sensitivity']:.4f}  "
                  f"superfamily {r['SCOPe superfamily sensitivity']:.4f}  "
                  f"fold {r['SCOPe fold sensitivity']:.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results/scope_gap_check.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + df.round(4).to_string(index=False))
    base = df[(df.method == "ESM3Di") & (df["gap open"] == 10)].iloc[0]
    for go in (12, 14):
        r = df[(df.method == "ESM3Di") & (df["gap open"] == go)].iloc[0]
        print(f"\nESM3Di gap-open {go} vs 10: family {r['SCOPe family sensitivity']-base['SCOPe family sensitivity']:+.4f}  "
              f"superfamily {r['SCOPe superfamily sensitivity']-base['SCOPe superfamily sensitivity']:+.4f}")


if __name__ == "__main__":
    main()

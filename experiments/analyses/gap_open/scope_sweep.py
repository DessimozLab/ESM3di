"""The general regression guard: sweep gap-open on the full SCOPe40 viral set (15,966 domains).

Three differences from the earlier check in substitution_matrix/scope_gap_check.py, each of which matters for
a default-changing decision:

* the **full 15,966-domain set**, not the 4,000-domain subset. Sensitivity up to the first false positive is
  not scale-invariant (more targets, more chances of an early false positive), so a subset result does not
  transfer to the released benchmark's scale.
* **globally unique hierarchy labels** throughout. The parent-relative sccs indices used by the published run
  make `a.1.1.1` and `b.1.1.1` compare as the same fold.
* **ProstT5 and structure-derived 3Di swept alongside ESM3Di**, each against its own database, so a penalty
  effect is separable from an ESM3Di-specific one and from a predicted-3Di-general one.

Search settings are the published ones (`--exhaustive-search -e INF`), with gap-open varied.
"""
import os
import subprocess
import pathlib
import sys
import time
from pathlib import Path

import pandas as pd

ANALYSES = Path("/users/fweikert/ESM3di/experiments/analyses")
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
import evaluate_searches as ev                                   # noqa: E402

from common import FOLDSEEK, RESULTS, read_fasta, read_foldseek_ss, write_foldseek_db                              # noqa: E402

# Coarser grid than the family sweep: each point is a 15,966 x 15,966 exhaustive search.
GAP_OPENS = [10, 12, 14, 16]

SCOPE = Path("/scratch/fweikert/data/scope_benchmark/foldseek")
WORK = Path("/scratch/fweikert/gap_open_scope")
# Overridable so the full set can use a wider allocation than the subset did.
THREADS = os.environ.get("GAP_OPEN_THREADS", "8")
# Each method is searched against its own database: that is how the method would be deployed.
FULL = {"ESM3Di": SCOPE / "scope40_viral_esm3di",
        "ProstT5": SCOPE / "scope40_viral_prostt5",
        "structure 3Di": SCOPE / "scope40_viral"}


def methods(subset):
    """Databases to sweep. `subset` restricts to the 4,000 domains of the tau-sweep subset, which is 16x
    cheaper and fits a short queue slot; the full 15,966-domain set is the released benchmark's scale.
    Sensitivity up to the first false positive is not scale-invariant (FINDINGS 11), so subset and full
    numbers are not interchangeable -- but the gap-open contrast is measured within one scale either way.

    The subset databases are rebuilt from (amino acids, 3Di string) pairs rather than cut out with
    `foldseek createsubdb`, which fails on these header databases and leaves a partial database behind that
    a later run would silently reuse. Rebuilding also guarantees one shared identifier set across methods.
    """
    if not subset:
        return FULL
    out_dir = WORK / "subset_dbs"
    out_dir.mkdir(parents=True, exist_ok=True)
    aa = {n: s for n, s in read_fasta(ev.WORK / "scope_subset_aa.fasta")}
    three_di = {name: read_foldseek_ss(db) for name, db in FULL.items()}
    ids = sorted(n for n in aa if all(n in t and len(t[n]) == len(aa[n]) for t in three_di.values()))
    print(f"subset: {len(ids)} of {len(aa)} domains carried by all three 3Di sources", flush=True)
    dbs = {}
    for name, strings in three_di.items():
        db = out_dir / f"{name.split()[0].lower()}_db"
        if not pathlib.Path(str(db) + ".dbtype").exists():
            write_foldseek_db([(i, aa[i]) for i in ids], [(i, strings[i]) for i in ids], str(db))
        dbs[name] = db
    return dbs


def classes():
    """Globally unique fold / superfamily / family labels from the SCOPe sccs string."""
    cla = pd.read_csv(ev.SCOPE / "scope" / "dir.cla.scope.txt", sep="\t", header=None, skiprows=4,
                      names=["id", "parent", "something", "class", "sunid", "hierarchy"])
    p = cla["class"].str.split(".", expand=True)
    return pd.DataFrame({"fo": p[0] + "." + p[1],
                         "sf": p[0] + "." + p[1] + "." + p[2],
                         "fa": cla["class"]}).set_index(cla["id"])


def search(db, gap_open, slug, keep=False):
    """All-vs-all at one gap-open, returning the (query, target) table in Foldseek's output order."""
    out = WORK / f"{slug}_go{gap_open}.tsv"
    if out.exists():
        return out
    WORK.mkdir(exist_ok=True)
    aln, tmp = WORK / f"{slug}_aln{gap_open}", WORK / f"tmp_{slug}_{gap_open}"
    t0 = time.time()
    subprocess.run([FOLDSEEK, "search", "--exhaustive-search", "-e", "INF", "--threads", THREADS,
                    "--gap-open", f"aa:{gap_open},nucl:{gap_open}",
                    str(db), str(db), str(aln), str(tmp)], check=True, capture_output=True)
    subprocess.run([FOLDSEEK, "convertalis", "--threads", THREADS, "--format-output", "query,target",
                    str(db), str(db), str(aln), str(out)], check=True, capture_output=True)
    print(f"    searched in {time.time() - t0:.0f}s", flush=True)
    if not keep:                                  # the alignment database is ~10 GB per run
        subprocess.run(["rm", "-rf", str(tmp)] + [str(p) for p in WORK.glob(f"{slug}_aln{gap_open}*")],
                       check=False)
    return out


def main(subset=False):
    RESULTS.mkdir(exist_ok=True)
    cl = classes()
    rows = []
    selected = methods(subset)
    scale = "4,000-domain subset" if subset else "full 15,966-domain set"
    print(f"SCOPe40 viral, {scale}", flush=True)
    for method, db in selected.items():
        slug = method.split()[0].lower() + ("_sub" if subset else "")
        print(f"\n{method}", flush=True)
        for go in GAP_OPENS:
            tsv = search(db, go, slug)
            r = {"method": method, "gap open": go, **ev.scope_sensitivity(tsv, cl)}
            rows.append(r)
            print(f"  gap-open {go:2d}  family {r['SCOPe family sensitivity']:.4f}"
                  f"  superfamily {r['SCOPe superfamily sensitivity']:.4f}"
                  f"  fold {r['SCOPe fold sensitivity']:.4f}", flush=True)
            pd.DataFrame(rows).to_csv(
                RESULTS / ("scope_sweep_subset.csv" if subset else "scope_sweep.csv"), index=False)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("\n" + df.round(4).to_string(index=False))
    df["scale"] = scale
    df.to_csv(RESULTS / ("scope_sweep_subset.csv" if subset else "scope_sweep.csv"), index=False)
    print("\n=== change against gap-open 10 ===")
    for method in selected:
        d = df[df["method"] == method].set_index("gap open")
        base = d.loc[10]
        for go in [g for g in GAP_OPENS if g != 10]:
            print(f"  {method:14s} go {go:2d}  "
                  + "  ".join(f"{lvl} {d.loc[go, f'SCOPe {lvl} sensitivity'] - base[f'SCOPe {lvl} sensitivity']:+.4f}"
                              for lvl in ("family", "superfamily", "fold")))


if __name__ == "__main__":
    main(subset="--subset" in sys.argv)

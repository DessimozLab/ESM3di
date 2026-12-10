"""Re-score the SCOPe searches with CORRECT hierarchical labels.

`evaluate_searches.scope_classes` (and the notebook it reimplements) split the sccs string "a.1.1.1" and keep
fields 1,2,3 -- but those are indices RELATIVE TO THE PARENT, not global identifiers. So "a.1.1.1" and
"b.1.1.1" compare as the same fold, superfamily and family. Across SCOPe there are 403 distinct fold indices
against 1,485 real folds, 64 superfamily indices against 2,368 real superfamilies, and 88 family indices
against 5,431 real families. Because a different-fold hit that happens to share a fold index is not counted
as a false positive, the first false positive is found too late and sensitivity is inflated.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ANALYSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
import evaluate_searches as ev

WORK = Path("/scratch/fweikert/scope_gap")


def classes(correct):
    cla = pd.read_csv(ev.SCOPE / "scope" / "dir.cla.scope.txt", sep="\t", header=None, skiprows=4,
                      names=["id", "parent", "something", "class", "sunid", "hierarchy"])
    p = cla["class"].str.split(".", expand=True)
    if correct:                       # cumulative, globally unique
        fo, sf, fa = p[0] + "." + p[1], p[0] + "." + p[1] + "." + p[2], cla["class"]
    else:                             # as published: parent-relative indices
        fo, sf, fa = p[1], p[2], p[3]
    return pd.DataFrame({"fo": fo, "sf": sf, "fa": fa}).set_index(cla["id"])


def main():
    rows = []
    for correct in (False, True):
        cl = classes(correct)
        for go in (10, 12, 14):
            tsv = WORK / "esm3di" / f"aln_go{go}.tsv"
            if not tsv.exists():
                continue
            rows.append({"labels": "correct (global)" if correct else "as published (parent-relative)",
                         "gap open": go, **ev.scope_sensitivity(tsv, cl)})
    df = pd.DataFrame(rows)
    df.to_csv(Path(__file__).resolve().parent / "results/scope_gap_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    for lab in df["labels"].unique():
        d = df[df["labels"] == lab].set_index("gap open")
        print(f"\n{lab}: gap-open 12 vs 10 -> family "
              f"{d.loc[12,'SCOPe family sensitivity']-d.loc[10,'SCOPe family sensitivity']:+.4f}, superfamily "
              f"{d.loc[12,'SCOPe superfamily sensitivity']-d.loc[10,'SCOPe superfamily sensitivity']:+.4f}")


if __name__ == "__main__":
    main()

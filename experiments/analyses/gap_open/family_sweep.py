"""Sweep Foldseek's gap-open penalty over the four viral-family distant-homologue benchmarks.

For every (family, 3Di source, gap-open) this records the search metrics the benchmarks report, the
threshold-free recovery above each configuration's own non-homologous background, and the alignment
statistics the fold-tree pipeline consumes (fident, alnlen) -- which no previous sweep measured.

Structure-derived 3Di is swept alongside ESM3Di as the control that separates a penalty effect from an
ESM3Di-specific one.
"""
import numpy as np
import pandas as pd

from common import FAMILIES, GAP_OPENS, GAP_SET, RESULTS, benchmark, score, search


def main():
    RESULTS.mkdir(exist_ok=True)
    rows, protein_rows = [], []
    for family in FAMILIES:
        tag = FAMILIES[family][0]
        ids, protein, group, dbs = benchmark(family)
        print(f"\n{family}: {len(ids)} proteins, {len(set(protein))} classes, {len(set(group))} genera",
              flush=True)
        for method, db in dbs.items():
            for go in GAP_OPENS:
                tsv = search(db, go, tag, method)
                main_t, per_p = score(tsv, ids, protein, group)
                rows.append({"family": family, "method": method, "gap open": go, **main_t})
                for p_, v in per_p.items():
                    protein_rows.append({"family": family, "protein": p_, "method": method,
                                         "gap open": go, "gap set": (family, p_) in GAP_SET, **v})
                print(f"  {method:14s} go {go:2d}  AUC {main_t['distant AUC (E-value)']:.4f}"
                      f"  sens {main_t['sensitivity to 1st FP']:.4f}"
                      f"  FP {main_t['cross-protein pairs E<1e-3']:4d}"
                      f"  bg-recov {main_t['recovered above own background p99.9 (%)']:5.1f}%"
                      f"  fident(d) {main_t['median fident, distant']:.3f}"
                      f"  alnlen(d) {main_t['median alnlen, distant']:5.0f}"
                      f"  alnlen(x) {main_t['median alnlen, cross-protein']:5.0f}", flush=True)
                pd.DataFrame(rows).to_csv(RESULTS / "family_sweep.csv", index=False)
                pd.DataFrame(protein_rows).to_csv(RESULTS / "family_sweep_by_protein.csv", index=False)

    # gap-set mean sensitivity, the bar the retraining pilots are judged on
    pp = pd.DataFrame(protein_rows)
    gapset = (pp[pp["gap set"]].groupby(["method", "gap open"])["sensitivity to 1st FP"].mean()
              .rename("gap-set mean sensitivity").reset_index())
    gapset.to_csv(RESULTS / "family_sweep_gapset.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== gap-set mean sensitivity ===")
    print(gapset.pivot(index="gap open", columns="method",
                       values="gap-set mean sensitivity").round(4).to_string())
    print("\ndone")


if __name__ == "__main__":
    main()

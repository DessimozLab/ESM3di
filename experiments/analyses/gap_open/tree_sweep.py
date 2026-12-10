"""Does gap-open change the fold trees? The question no previous sweep asked.

`esm3di foldtree` never applies an E-value threshold: it runs `easy-search --exhaustive-search -e inf`,
keeps `fident` for every pair, and turns `1 - fident` into a distance
([foldseekres2distmat_simple.py](../../../src/esm3di/workflow/scripts/foldseekres2distmat_simple.py)). So a
gap-open change reaches the trees only through the alignments, and the earlier sweeps scored search
sensitivity alone. Two effects could work against each other:

* raising gap-open truncates alignments between distant sequences, which raises `fident` if the surviving
  alignment is the better-matching core (shorter denominator), and
* it removes the coil-driven over-extension that inflates ESM3Di's alignments between unrelated sequences.

Both move `1 - fident` and therefore the topology. This rebuilds the *Flaviviridae* glycoprotein trees from
the all-vs-all tables of [family_sweep.py](family_sweep.py) at each gap-open and scores them exactly as
`flaviviridae_trees.ipynb` does, with a paired delete-20% jackknife to say whether any change exceeds
taxon-sampling noise.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from Bio import Phylo

from common import (ANALYSES, FAMILIES, GAP_OPENS, RESULTS, benchmark, labels as family_labels,
                    search, strip)

sys.path.insert(0, str(ANALYSES / "phylogeny" / "shared"))
from foldtree_resample import build_tree, distance_matrix, jackknife   # noqa: E402
from monophyly import (_splits, glycoprotein_labels, relabel_tree, root_to_tip_depths,   # noqa: E402
                       score_monophyly, ultrametricity)

INPUTS = ANALYSES / "phylogeny/flaviviridae/inputs"
# The snakemake conda env that `esm3di foldtree` installed was removed by a scratch cleanup; this is the
# same quicktree version (2.5) from the same channel, installed by run_all.sbatch if missing.
QUICKTREE = Path("/scratch/fweikert/envs/gapopen/bin/quicktree")
PROTEINS = {"E": "E0", "E1": "E1", "E2": "E2"}      # tree dataset -> protein code in the benchmark labels
METHODS = ["ESM3Di", "structure 3Di", "ProstT5"]
REPLICATES = 100
FRACTION = 0.8
JACKKNIFE_GAPS = [10, 12]
WORKERS = 12


def tip_labels():
    """Six-letter group code per sequence, as the tree notebooks use it."""
    lab = {strip(k): v for k, v in glycoprotein_labels(
        {p: INPUTS / f"refolded_fullglyco_{p}_aa.fas" for p in PROTEINS}).items()}
    return {k: v for k, v in lab.items() if v[4:6] != "UN"}


def allvall(tsv, keep):
    """Query, target, fident of an all-vs-all table, restricted to `keep`.

    A pair's fident does not depend on which other sequences are in the database (the search is exhaustive
    with -e inf), so subsetting the family-wide table equals rerunning the workflow on the subset -- the
    same equivalence `flaviviridae_jackknife.ipynb` relies on.
    """
    t = pd.read_table(tsv, header=None, usecols=[0, 1, 2], names=["query", "target", "fident"])
    for c in ("query", "target"):
        t[c] = t[c].map(strip)
    t["fident"] = t["fident"].astype(float).fillna(0)
    return t[t["query"].isin(keep) & t["target"].isin(keep)]


def rf(tree_a, tree_b):
    """Normalised Robinson-Foulds distance: share of bipartitions not shared by the two trees."""
    _, sa = _splits(Phylo.read(str(tree_a), "newick"))
    _, sb = _splits(Phylo.read(str(tree_b), "newick"))
    return float(len(sa ^ sb) / (len(sa) + len(sb))) if (sa or sb) else 0.0


def main():
    RESULTS.mkdir(exist_ok=True)
    lab = tip_labels()
    ids, protein, group, dbs = benchmark("Flaviviridae")
    tag = FAMILIES["Flaviviridae"][0]
    by_protein = {code: {i for i, p in zip(ids, protein) if p == code and i in lab}
                  for code in PROTEINS.values()}
    by_protein["E/E1/E2"] = {i for i in ids if i in lab}           # the combined tree

    tables, rows = {}, []
    for method in METHODS:
        for go in GAP_OPENS:
            tsv = search(dbs[method], go, tag, method)
            for dataset, keep in by_protein.items():
                tables[(method, go, dataset)] = allvall(tsv, keep)

    trees = {}
    for method in METHODS:
        for dataset in by_protein:
            for go in GAP_OPENS:
                table = tables[(method, go, dataset)]
                workdir = Path(tempfile.mkdtemp())
                rooted = build_tree(table, workdir, QUICKTREE)
                labelled = relabel_tree(rooted, workdir / "labelled.nwk", lab)
                trees[(method, go, dataset)] = labelled
                mono, internal, fraction = score_monophyly(labelled, verbose=False)
                _, dist = distance_matrix(table)
                iu = np.triu_indices(dist.shape[0], 1)
                depths = np.array(list(root_to_tip_depths(labelled).values()))
                rows.append({
                    "dataset": dataset, "method": method, "gap open": go, "tips": len(table["query"].unique()),
                    "monophyly fraction": fraction, "monophyletic nodes": mono, "internal nodes": internal,
                    "root-to-tip CV": float(np.sqrt(ultrametricity(labelled))),
                    "normalised root-to-tip variance": float(ultrametricity(labelled)),
                    "mean root-to-tip depth": float(depths.mean()),
                    "mean pairwise distance": float(dist[iu].mean()),
                    "median pairwise distance": float(np.median(dist[iu])),
                    "RF to gap-open 10": rf(trees[(method, 10, dataset)], labelled),
                })
                print(f"  {method:14s} {dataset:7s} go {go:2d}  monophyly {fraction:.4f}"
                      f"  CV {np.sqrt(ultrametricity(labelled)):.4f}"
                      f"  mean dist {dist[iu].mean():.4f}"
                      f"  RF(go10) {rows[-1]['RF to gap-open 10']:.4f}", flush=True)
                pd.DataFrame(rows).to_csv(RESULTS / "tree_sweep.csv", index=False)

    # Paired delete-20% resampling. Cached: it is descriptive only (see resampling_summary) and the user
    # asked that no further compute go into it, so an existing table is reused rather than recomputed.
    if (RESULTS / "tree_jackknife.csv").exists():
        print("\n=== resampling table already present, not recomputed ===", flush=True)
        resampling_summary()
        print("\ndone")
        return
    print("\n=== paired delete-20% resampling, gap-open 10 against 12 (descriptive) ===", flush=True)
    jk = []
    for method in METHODS:
        for dataset in by_protein:
            arms = {f"gap-open {go}": tables[(method, go, dataset)] for go in JACKKNIFE_GAPS}
            table = jackknife(arms, lab, QUICKTREE, replicates=REPLICATES, fraction=FRACTION,
                              seed=1, workers=WORKERS)
            jk.append(table.assign(dataset=dataset, arm_method=method))
            wide = table.pivot(index="replicate", columns="method", values="fraction")
            d = wide["gap-open 12"] - wide["gap-open 10"]
            print(f"  {method:14s} {dataset:7s} mean difference {d.mean():+.4f}"
                  f"  [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]"
                  f"  replicates favouring 12: {int((d > 0).sum())}/{len(d)}", flush=True)
            pd.concat(jk, ignore_index=True).to_csv(RESULTS / "tree_jackknife.csv", index=False)

    summary = []
    for table in jk:
        wide = table.pivot(index="replicate", columns="method", values="fraction")
        d = wide["gap-open 12"] - wide["gap-open 10"]
        cv = table.pivot(index="replicate", columns="method", values="root_to_tip_cv")
        summary.append({"method": table["arm_method"].iloc[0], "dataset": table["dataset"].iloc[0],
                        "monophyly difference (12 - 10)": d.mean(),
                        "CI low": np.percentile(d, 2.5), "CI high": np.percentile(d, 97.5),
                        "replicates favouring 12": int((d > 0).sum()), "replicates": len(d),
                        "root-to-tip CV difference (12 - 10)":
                            float((cv["gap-open 12"] - cv["gap-open 10"]).mean())})
    pd.DataFrame(summary).to_csv(RESULTS / "tree_jackknife_summary.csv", index=False)
    print("\ndone")


if __name__ == "__main__":
    main()


def resampling_summary():
    """Descriptive summary of the paired delete-20% replicates.

    NO significance test is computed here, deliberately. Each replicate keeps 80% of the sequences, so any
    two replicates share about two thirds of their tips: the replicates are not independent draws and the
    effective sample size is far below the replicate count. A sign test or a percentile interval over them
    would report a confidence the design cannot support. What the replicates legitimately show is whether
    the direction of a change is consistent under taxon sampling, so only the direction and the share are
    reported, as descriptive statistics.
    """
    jk = pd.read_csv(RESULTS / "tree_jackknife.csv")
    rows = []
    for (method, dataset), g in jk.groupby(["arm_method", "dataset"]):
        wide = g.pivot(index="replicate", columns="method", values="fraction")
        cv = g.pivot(index="replicate", columns="method", values="root_to_tip_cv")
        d = wide["gap-open 12"] - wide["gap-open 10"]
        dcv = cv["gap-open 12"] - cv["gap-open 10"]
        rows.append({"method": method, "dataset": dataset, "replicates": len(d),
                     "mean monophyly difference (12 - 10)": d.mean(),
                     "replicates favouring 12": int((d > 0).sum()),
                     "replicates favouring 10": int((d < 0).sum()), "ties": int((d == 0).sum()),
                     "mean root-to-tip CV difference (12 - 10)": dcv.mean(),
                     "replicates more clock-like at 12": int((dcv < 0).sum())})
    out = pd.DataFrame(rows).sort_values(["method", "dataset"])
    out.to_csv(RESULTS / "tree_resampling_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(4).to_string(index=False))
    return out

"""An external check on every partition, independent of the structure-derived reference.

Why. Every number in compare_clusters.py is measured against the clustering of structure-derived 3Di, which
is treated as truth. It is a good reference, but it is not ground truth: it is itself a Foldseek clustering of
predicted structures, and a shared failure would be invisible. This script scores every partition -- the
reference included -- against protein annotation, which is wrong in different ways than structure is.

What is NOT measured, and why. The obvious test, "do proteins with the same functional label land in the same
cluster", is the wrong question with these labels. "capsid" covers 754 unrelated species here; an adenovirus
hexon and a picornavirus VP1 share the word and nothing else. A method would be penalised for correctly
keeping them apart.

What IS measured: label DISCORDANCE. A predicted cluster holding both a labelled polymerase and a labelled
capsid is a false merge on evidence that owes nothing to structure. Discordance is therefore a one-sided
error signal -- a low rate is not proof of a good partition, but a high rate is evidence of over-merging.
This is exactly the failure mode the chimeric-cluster columns flag against the structural reference, so the
two should agree; where they do not, the structural reference is the thing to doubt.

One confound to carry into the reading. A partition that merges aggressively produces larger clusters, and
a larger cluster has more chances to contain two labels, so the discordance rate is not independent of
cluster size -- it partly re-measures the merging it is meant to detect independently. That is acceptable
here because merging is exactly the failure under test and the evidence is external, but it means the rate
cannot be compared between arms with very different cluster-size distributions without also looking at
"mean distinct labels per testable cluster" and at the predicted-cluster counts in cluster_agreement.csv.

Limits, stated plainly. Only 13.4% of the proteins (7,289 of 54,493) carry exactly one curated label, and
those are the well-studied ones, so coverage is biased. The vocabulary is coarse: "polymerase" conflates RdRp
with DNA polymerase, and a cluster mixing those is counted as concordant. The numbers are therefore only
meaningful as a comparison between methods measured on identical proteins, never as an absolute error rate.
"""
import os, re
from pathlib import Path
import pandas as pd

WORK = Path(os.environ.get("CLUSTER_CMP_WORK", "/scratch/fweikert/cluster_cmp"))
HERE = Path(__file__).resolve().parent

# Deliberately conservative: terms that name a protein's function unambiguously enough that two of them in
# one cluster is a merge no one would defend. Proteins matching zero terms, or more than one, are unlabelled.
TERMS = {
    "capsid": r"\b(?:capsid|coat protein)\b",
    "nucleoprotein": r"\b(?:nucleoprotein|nucleocapsid)\b",
    "polymerase": r"\b(?:polymerase|rdrp)\b",
    "glycoprotein": r"\bglycoprotein\b",
    "protease": r"\b(?:protease|proteinase)\b",
    "helicase": r"\bhelicase\b",
    "matrix": r"\bmatrix protein\b",
    "integrase": r"\bintegrase\b",
    "terminase": r"\bterminase\b",
    "thymidine kinase": r"\bthymidine kinase\b",
    "ribonucleotide reductase": r"\bribonucleotide reductase\b",
    "portal": r"\bportal\b",
    "fusion": r"\bfusion protein\b",
    "phosphoprotein": r"\bphosphoprotein\b",
}


def curated_labels(sel):
    name = sel["name"].fillna("").str.lower()
    hits = pd.DataFrame({k: name.str.contains(v, regex=True) for k, v in TERMS.items()})
    exactly_one = hits.sum(axis=1) == 1
    lab = pd.Series(pd.NA, index=sel.index, dtype=object)
    lab[exactly_one] = hits[exactly_one].idxmax(axis=1)
    return pd.Series(lab.to_numpy(), index=sel["id"].to_numpy())


def main():
    sel = pd.read_csv(WORK / "selection.csv")
    lab = curated_labels(sel).dropna()
    print(f"{len(lab)} of {len(sel)} proteins carry exactly one curated label "
          f"({100*len(lab)/len(sel):.1f}%), {lab.nunique()} distinct labels\n")

    rows = []
    for tsv in sorted(WORK.glob("clust_*_cluster.tsv")):
        tag = tsv.name[len("clust_"):-len("_cluster.tsv")]
        d = pd.read_table(tsv, header=None, names=["rep", "member"], dtype=str)
        d["label"] = d["member"].map(lab)
        d = d[d["label"].notna()]
        g = d.groupby("rep")["label"]
        n_lab, n_distinct = g.size(), g.nunique()
        testable = n_lab >= 2                      # a cluster with one labelled member cannot disagree
        if not testable.any():
            continue
        discordant = (n_distinct > 1) & testable
        size = n_lab[testable]
        rows.append({
            "run": tag,
            "labelled proteins clustered": int(n_lab.sum()),
            "clusters with >=2 labelled members": int(testable.sum()),
            "label-discordant clusters (%)": 100 * float(discordant.sum() / testable.sum()),
            "labelled proteins in a discordant cluster (%)":
                100 * float(n_lab[discordant].sum() / size.sum()),
            "mean distinct labels per testable cluster": float(n_distinct[testable].mean()),
            "largest discordant cluster (labelled members)":
                int(n_lab[discordant].max()) if discordant.any() else 0,
        })

    t = pd.DataFrame(rows).sort_values("label-discordant clusters (%)")
    (HERE / "results").mkdir(exist_ok=True)
    t.to_csv(HERE / "results/external_label_check.csv", index=False)
    pd.set_option("display.width", 240)
    print(t.round(3).to_string(index=False))
    print("\nLower is better. The reference arms are included deliberately: they are the scale against which\n"
          "a predicted arm's discordance should be read, not zero.")


if __name__ == "__main__":
    main()

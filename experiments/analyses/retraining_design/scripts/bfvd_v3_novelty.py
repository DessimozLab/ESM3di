"""What does BFVD v3 add over v2? Novelty rate, taxonomy of the novel entries, coverage of the weak families.

The 300,000 sampled keys must be drawn with a real RNG, e.g.

    keys = np.loadtxt(V3 + ".lookup", dtype=np.int64, usecols=0)
    np.savetxt("sample2.keys", np.sort(np.random.default_rng(0).choice(keys, 300000, replace=False)), fmt="%d")

A first attempt used shuf --random-source=<(yes 7), whose constant byte stream makes shuf degenerate: two
deciles of the database drew zero entries. Realm composition happened to survive that, but the sampling was
redone properly and every number here comes from the uniform sample (validated decile counts 29.7k-30.2k).
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path
W = Path("/scratch/fweikert/v3novel")
V3 = Path("/scratch/fweikert/data/bfvd_overlap/tmp/13810783857783987779/bfvd_foldseekdb")
TAX = Path("/scratch/fweikert/data/scope_benchmark/ncbi")

sample = pd.read_csv(W / "sample2.keys", header=None, names=["key"])
hits = pd.read_table(W / "sample2_hits.tsv", header=None,
                     names=["query", "target", "fident", "alnlen", "qcov", "tcov", "evalue"])
with_hit = set(hits["query"].astype(str))
# the query ids in convertalis output are accessions, map back through the sub-db lookup
lookup = {}
for line in open(W / "sample2.lookup"):
    k, name, _ = line.rstrip("\n").split("\t")
    lookup[int(k)] = name
sample["name"] = sample["key"].map(lookup)
sample["novel"] = ~sample["name"].isin(with_hit)
print(f"sampled {len(sample)} of 5,776,417 v3 entries")
print(f"no v2 sequence homologue (E<1e-3, -s 7.5): {sample['novel'].sum()} ({100*sample['novel'].mean():.2f}%)")
print(f"  -> extrapolated over v3: {int(sample['novel'].mean()*5776417):,} entries, against 351,242 in v2")
best = hits.sort_values("evalue").drop_duplicates("query")
print(f"\nfor the {len(best)} with a hit, best identity to v2: median {best['fident'].median():.2f}, "
      f">=90%: {100*(best['fident']>=0.9).mean():.0f}%, >=50%: {100*(best['fident']>=0.5).mean():.0f}%")

# taxonomy
taxid = {}
for line in open(V3 / "bfvd_mapping"):
    k, t = line.split()
    taxid[int(k)] = int(t)
sample["taxid"] = sample["key"].map(taxid)
parent, rank = {}, {}
for line in open(TAX / "nodes.dmp"):
    f = [x.strip() for x in line.split("|")[:3]]
    parent[int(f[0])] = int(f[1]); rank[int(f[0])] = f[2]
name = {}
for line in open(TAX / "names.dmp"):
    f = [x.strip() for x in line.split("|")]
    if f[3] == "scientific name":
        name[int(f[0])] = f[1]

def lineage(t, wanted=("family", "order", "class", "phylum", "kingdom", "realm")):
    out, seen = {}, set()
    while t and t not in seen and t != 1:
        seen.add(t)
        if rank.get(t) in wanted:
            out[rank[t]] = name.get(t, str(t))
        t = parent.get(t, 1)
    return out

cache = {}
for col in ("family", "realm"):
    sample[col] = [cache.setdefault(t, lineage(t)).get(col, "unassigned") for t in sample["taxid"]]

print("\n== novelty rate by viral realm (realms with >=1000 sampled entries)")
g = sample.groupby("realm").agg(sampled=("novel", "size"), novel=("novel", "sum"))
g["novel (%)"] = 100 * g["novel"] / g["sampled"]
print(g[g["sampled"] >= 1000].sort_values("novel (%)", ascending=False).round(1).to_string())

print("\n== families contributing the most NOVEL entries")
nov = sample[sample["novel"]]
top = nov["family"].value_counts().head(12).rename("novel entries").to_frame()
top["sampled in family"] = sample["family"].value_counts().reindex(top.index)
top["novel (%)"] = (100 * top["novel entries"] / top["sampled in family"]).round(1)
print(top.to_string())

print("\n== the benchmark families")
for fam in ["Rhabdoviridae", "Flaviviridae", "Picornaviridae", "Paramyxoviridae", "Phenuiviridae"]:
    b = sample[sample["family"] == fam]
    if len(b):
        print(f"  {fam:18s} sampled {len(b):5d}  novel {b['novel'].sum():4d} ({100*b['novel'].mean():5.1f}%)")
    else:
        print(f"  {fam:18s} not sampled")
sample.to_csv(W / "sample2_novelty.csv", index=False)

# Clustering a viral protein set: predicted 3Di versus amino acids

> **Result.** Below 20% amino-acid identity — the only regime either proposed pipeline operates in — ESM3Di
> recovers **19.8% of clusters exactly against MMseqs2's 2.2%**, a ninefold advantage over sequence, and beats
> ProstT5's best (16.1%). Purity can be raised from 0.71 to 0.86 by tightening to E ≤ 1e-9, at the cost of
> halving the yield. The bound: at matched purity the structural reference recovers 39.6% exactly, so
> predicted 3Di delivers about a quarter of what real structures would.
>
> Above 30% identity MMseqs2 wins by as much in the other direction (91% vs 70% exact recovery above 50%), so
> the two are good at opposite ends. The **aggregate** ARI is a three-way tie (0.694 / 0.692 / 0.689) purely
> because 48% of this dataset's testable clusters sit above 50% identity — it averages over the regime neither
> pipeline targets and should not be read as a result.
> See [cluster_comparison.ipynb](cluster_comparison.ipynb), which closes with what this means for the two
> proposed directions.

**Question.** A proposed pipeline clusters a large viral protein set on ESM3Di-predicted 3Di, keeps clusters
that sit at or below the amino-acid twilight zone, and builds structure-based trees on those. Every benchmark
in this project so far scores *pairwise search*; clustering is a different operation, because it aggregates
evidence over many pairs into a partition. A method can rank individual pairs poorly and still recover good
partitions, or the reverse. Nothing measured so far says which happens here.

**What is compared.** The same proteins clustered four ways with identical coverage, coverage mode and
cluster mode: on the structures' own 3Di (the reference), on ESM3Di's prediction, on ProstT5's prediction,
and — the arm that decides whether any of this is worth doing — on the **amino acids** with MMseqs2 at
sensitive settings (`-s 7.5 --max-seqs 1000`).

The amino-acid arm was missing from the first pass (job 21929240), which made the central question
unanswerable: without it, an ARI of 0.51 cannot be called good or bad. It was added by
[run_followup.sbatch](run_followup.sbatch) (job 21961921) together with the runs needed to make every
comparison a matched one, and an external check that does not consult the structural reference at all.

**Data.** Viro3D (Litvin et al. 2025, Zenodo 10.5281/zenodo.15622906): the deposited Foldseek database
(`foldseekViro3D.tar.gz`, 570 MB) carries structure-derived 3Di for all 85,162 proteins, and the metadata
carries their sequences. After filtering, **54,493 proteins from 2,752 ICTV exemplar species**, median length
252.

Selection filters, and why:
- `Peptide Category == protein` (drops 15,856) — regions and peptides are fragments of larger entries and
  would confound cluster membership.
- ColabFold pLDDT >= 50 (drops 9,658) — the convention the distant-homologue benchmarks use.
- **ColabFold models only** (drops 4,682) — the deposited database mixes `CF-` (ColabFold, 79,036) and `EF-`
  (ESMFold, 6,126) entries. ESMFold reaches pLDDT >= 0.7 on under 1.2% of residues for viral proteins
  ([esmfold_check](../esmfold_check/README.md)), so mixing the two would corrupt the reference partition.
- length 30–2000 and sequence/3Di length agreement (drops 473).

## Design

Clustering: `foldseek cluster` then `createtsv`, with `-c 0.8 --cov-mode 0 --cluster-mode 0
--alignment-type 2` held fixed. Only the 3Di track and the E-value change.

The reference partition is structure-derived 3Di at E < 1e-3. The ESM3Di side is **swept** over
E = 1e-5, 1e-3, 1e-1, 10, because ESM3Di's E-values are anti-conservative for its own output — the
non-homologous background bitscore is inflated 2–7x ([composition_bias](../composition_bias/README.md)) — so
a single shared threshold would not compare like with like. A `--gap-open 12` variant is included, since that
setting cuts spurious cross-protein hits 3–4x at no measurable sensitivity cost
([substitution_matrix](../substitution_matrix/README.md)) and spurious hits are the mechanism that would merge
unrelated clusters. The reference is also clustered at E = 1e-1 and 10, to show how much the reference
partition itself moves with the threshold — that bounds the agreement any method could reach.

**Metrics.** ARI, NMI and V-measure for overall agreement, computed sparsely (this environment has no
sklearn). **Homogeneity and completeness** are reported separately because they fail independently:
homogeneity falls when predicted clusters mix reference clusters (chimerism), completeness falls when
reference clusters are split. For a triage pipeline only chimerism is fatal — a chimeric cluster yields a tree
over unrelated proteins — while splitting costs recall, which triage can afford. Also reported: chimeric and
split rates directly, and per reference cluster the **recovery** (largest share of its members in one
predicted cluster) and **purity** (how much of that predicted cluster they make up).

All metrics are given both over all proteins and **excluding reference singletons**, because singletons agree
trivially in both partitions and would otherwise dominate every index.

**Stratification.** By the median within-cluster amino-acid identity of the reference cluster, from one
prefiltered all-vs-all on the reference database, and by mean ColabFold pLDDT. The pipeline only acts on
clusters below roughly 20–30% identity, so those bins carry the answer.

## Files

| | |
|---|---|
| [prepare_dataset.py](prepare_dataset.py) | selection and extraction of reference 3Di |
| [run_clustering.py](run_clustering.py) | ESM3Di inference, databases, all clustering runs, identity search |
| [compare_clusters.py](compare_clusters.py) | partition agreement, chimerism, stratification |
| [cluster_comparison.ipynb](cluster_comparison.ipynb) | presentation |
| [run.sbatch](run.sbatch) | GPU job: smoke subset first, then the full set |

Intermediates in `/scratch/fweikert/cluster_cmp` (not tracked).

## Validation done before the full run

- Metrics code checked on synthetic partitions: identical partitions give 1.0 throughout; an all-merged
  partition gives completeness 1.0 with homogeneity 0.87 and 100% chimerism / 0% splitting; an all-split
  partition gives the mirror image; a random partition gives ARI −0.002.
- The whole path run on a 7,468-protein subset, comparing the reference clustering at E < 1e-3 against the
  same data at E = 10. It behaves as expected: the looser threshold merges (1,347 → 970 clusters, 20.5%
  chimeric, 7.4% split), and recovery and purity fall monotonically as within-cluster identity drops
  (0.87 / 0.49 below 20% identity against 1.00 / 0.69 above 50%).
- Within-cluster identity was measured for 434 of 436 multi-member clusters in that subset.

## Known limitations

**Training overlap is unmeasured.** Viro3D's overlap with BFVD, ESM3Di's training set, has never been
quantified, and both are ColabFold models of viral proteins from overlapping sequence space. If a substantial
share of these proteins were in training, agreement is optimistic. The effect should be roughly uniform across
identity bins rather than concentrated in the low ones, so the *differential* between bins is more trustworthy
than the absolute level — but that is an argument, not a measurement.

**The reference is itself a prediction.** ColabFold models at pLDDT >= 50, not experimental structures, so
agreement is bounded by the reference's own reliability. The pLDDT stratification exists to show how much that
matters.

**Set-cover clustering is greedy and order-dependent**, so two partitions can differ partly from the
algorithm rather than from the input. Both sides use identical settings, which limits but does not remove this.

**No ProstT5 arm.** Omitted to keep the run short; adding it would cost about 45 minutes of GPU at 20.8 seq/s
plus four more clustering runs, and would show whether any predicted 3Di behaves this way or only ESM3Di's.

**Model revision.** `run_clustering.py` pins the Hugging Face snapshot `b32e8d3`, the revision the Zenodo
deposit records as the published weights. The repository's `main` has since moved to a revision that adds the
`cutter/` files, so resolving `main` no longer reproduces the published model.


## Follow-up (job 21961921): the baseline, the matched grid, and an external check

Three gaps in the first pass, and what closed them.

**1. No amino-acid baseline.** [run_mmseqs_aa.py](run_mmseqs_aa.py) clusters `aa.fasta` with MMseqs2 over the
same four E-values. It is given sensitive settings rather than defaults on purpose: a weak baseline would
flatter the 3Di arms by construction, which is the one outcome that would make the experiment worthless.

**2. An unmatched grid.** The first pass compared ESM3Di at gap-open 12 against ProstT5 at gap-open 10, and
had no reference arm at 1e-5 or at gap-open 12. Five runs were added, including the two controls that matter:
re-clustering the *structure-derived* 3Di at a changed setting. Those set the scale — changing only the gap
penalty on real 3Di costs 0.108 ARI, so perfect agreement was never the target.

That control also settles the gap-open question: ESM3Di improves 0.508 -> 0.577 moving to gap-open 12, which
is movement *toward* a fixed reference and cannot be produced by perturbation alone. Gap-open 12 is a real
improvement, as on SCOPe and in the distant-homologue benchmark.

It also retracts a first-pass reading. "ProstT5 beats ESM3Di" was an artifact of the unmatched settings: with
the grid complete the ordering flips with the setting, and at each method's own best the two are within 0.005.

**3. No criterion independent of the reference.** [external_labels.py](external_labels.py) scores every
partition — reference included — against protein annotation. It measures **label discordance** (a cluster
holding both a labelled polymerase and a labelled capsid is a false merge) rather than label co-clustering,
because "capsid" spans 754 unrelated species here and co-clustering would punish a method for correctly
separating an adenovirus hexon from a picornavirus VP1.

The ordering it produces reproduces the structural result from independent evidence: gap-open 12 beats 10 for
both predictors, tighter E-values beat looser, and the default E < 10 is catastrophic (67-69% discordant).
**MMseqs2's apparent win on this metric is a confound, not a result** — its 4.9% is below the structural
reference's own 8.1-11.0%, which cannot mean MMseqs2 clusters viral proteins better than their structures do.
A partition that merges less has smaller clusters and fewer chances to hold two labels. Read the column within
an arm, not across arms.

## Caveats that bound all of the above

Viro3D is a curated set of exemplar species and is far denser in close relatives than metagenomic data: half
its testable clusters sit above 50% identity, which is exactly where MMseqs2 is near-perfect. A
virosphere-scale set would shift toward the low-identity bins where the 3Di arms win, so the headline tie
would likely not survive that shift — and nothing here measures how far it would move. The reference is also
itself a clustering of predicted structures, so the ceiling is not a true ceiling.


## Third pass (job 21972331): the purity ceiling

Purity, not recovery, decides whether a low-identity cluster can be handed to a tree builder: a missed
relative gives an incomplete but correct tree, a foreign member gives a wrong one with nothing downstream to
reveal it. In the second pass ESM3Di's purity in the 0-20% bin was still rising as the threshold tightened
(0.469 at 1e-3/go10, 0.650 at 1e-5/go10, 0.712 at 1e-5/go12), so 1e-5 was not an optimum, only the tightest
setting tried. The sweep was extended to 1e-7 and 1e-9 for both predictors, with a reference arm at 1e-7.

| ESM3Di, gap-open 12 | purity | recovery | recovered exactly |
|---|---|---|---|
| E <= 1e-5 | 0.712 | 0.668 | **19.8%** |
| E <= 1e-7 | 0.816 | 0.598 | 12.5% |
| E <= 1e-9 | 0.861 | 0.554 | 10.3% |

Purity keeps improving to 0.861 but the yield halves, so there is no free optimum — the setting has to be
chosen against what happens downstream. 1e-5 maximises whole clusters recovered; 1e-9 is the honest default
if clusters go straight to a tree builder unvalidated.

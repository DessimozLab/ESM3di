# Distant homologue detection across the viral families, unified

**Why this exists.** The same question was previously answered in four places — `phylogeny/flaviviridae`,
two notebooks and two scripts under `phylogeny/viro3d` — each carrying its own copy of the scoring code. That
made the overall picture hard to read and let the implementations drift: one such drift was found and fixed
(a pair-direction convention that inflated every sensitivity by a mean of +0.007). This folder replaces them
with one benchmark set, one scoring module and one notebook.

**Question.** Given a viral protein, can its distant relatives be found — same protein class, different genus,
typically 10–30% amino-acid identity? Methods: 3Di from ColabFold/AlphaFold2 structures (the ceiling),
ESM3Di, ProstT5, MMseqs2 on sequences (the floor).

| | |
|---|---|
| [build_benchmark.py](build_benchmark.py) | assembles the set, predicts 3Di, runs every search |
| [metrics.py](metrics.py) | scoring: pair matrices, ROC AUC, AUPRC, sensitivity to the first false positive, detection by identity. Its module docstring is the authoritative statement of every definition |
| [unified_distant_homology.ipynb](unified_distant_homology.ipynb) | results and figures |
| [inputs/](inputs) | the family selections, carried here as data |

Both scripts depend only on numpy, pandas and the installed `esm3di` package — nothing is imported from
sibling analysis folders, and ESM3Di inference uses `ESM3DiPredictor()` with package defaults.
Intermediates go to `/scratch/fweikert/distant_homology`.

## The benchmark set — 2,536 proteins, six families

| family | proteins | groups | classes | go/no-go |
|---|---|---|---|---|
| Flaviviridae | 613 | 14 | E, E1, E2 | pass |
| Rhabdoviridae | 578 | 36 | N, P, M, G | pass |
| Orthoherpesviridae | 385 | 14 | 8 core genes | pass (marginal) |
| Papillomaviridae | 338 | 37 | E1, E2, E6, E7, L1, L2 | **fail** |
| Picornaviridae | 353 | 32 | VP1, 2B, 2C, 3A, 3C, 3D | pass |
| Paramyxoviridae | 269 | 17 | N, P, M, F | **fail** |

Every count reproduces the published per-family benchmarks exactly.

**Labels never come from a search** — classes are assigned by gene order along the genome, or by annotation
for the Orthoherpesviridae, whose gene order is rearranged between subfamilies.

**Two families that previously failed the screen are included, and flagged.** Paramyxoviridae and
Papillomaviridae were excluded earlier because their genera are not divergent enough for structure-derived 3Di
to be separable from the predictors. Keeping them answers a different question: excluding them biases any
estimate of behaviour across the virosphere, where such families are present. Because they contribute
"everything works here", **nothing in the notebook is pooled across families** — a pooled figure would reflect
the family mix rather than the method, the same failure measured in the SCOPe group-balancing.

## What is new beyond assembling the old results

1. **Three metrics per protein class.** The published numbers rest on sensitivity up to the first false
   positive, which is harsh by construction — one early error zeroes a query — and which demonstrably hid
   signal elsewhere in this project (on SCOPe at fold level it reads 0.005 while ROC AUC reads 0.676). ROC AUC
   and AUPRC are added per class. AUPRC carries the most weight: negatives outnumber positives by roughly 10:1
   to 40:1 per class, the regime where ROC AUC flatters a method.
2. **Detection-by-identity for every family**, previously only the Flaviviridae, and decomposed into three
   numbers per bin rather than one: detection at E < 1e-3 (operational), detection at E < 10 (permissive),
   and ROC AUC against all negatives (threshold-free). The spread between the first two isolates E-value
   calibration from alignment quality — which turns out to carry most of ESM3Di's deficit in the hardest
   identity bin.
3. **The two screened-out families**, reported separately.
4. **Macro-averages across families**, over protein classes and over families, reported both for all 31
   classes and for the 21 from discriminating families only, so the inflation the easy families cause is
   visible rather than buried.

## The three definitions everything rests on

Stated here, in `metrics.py`'s docstring, and in the notebook's second markdown cell.

**Distant homologue (positive).** Same protein class, different lineage — ICTV genus, or viral group for the
Flaviviridae. **Purely taxonomic: no identity threshold is applied.** A cross-lineage pair that happens to be
60% identical is still a positive. "Distant" describes where the pairs sit on average, not a filter imposed
on them, which is why the easy families stay visibly easy instead of being screened into looking hard.

**Negative.** A pair of different protein classes within the same family. Never across families.

**Identity.** Foldseek's `fident` — identical amino acids over the columns of the alignment — taken from one
common alignment, the structure-derived (ColabFold) one, and applied unchanged to every method. Local, not
global: the denominator is the aligned length. Because the alignment is structure-guided it spans whole
domains including divergent regions and so reports *lower* identity than a sequence-only alignment of the
same pair. The search is exhaustive, so all 118,073 distant pairs have a reference alignment; none is
zero-filled.

**Detected (%).** Of the distant pairs in an identity bin, the percentage whose pair E-value is below the
stated threshold. The search space is identical for every method (same proteins, same database size), so the
threshold is on comparable footing across methods — but the extreme-value fit behind the E-value is not,
which is exactly what comparing the 1e-3 and 10 columns measures.

## Data provenance

Structure-derived 3Di comes from deposited Foldseek databases, so no bulk structure download is needed:
Viro3D from Zenodo 10.5281/zenodo.15622906 (`foldseekViro3D.tar.gz`), and the AlphaFold2 database built by
`phylogeny/flaviviridae` for the glycoproteins.

**One trap worth recording.** The deposited Viro3D database substitutes **ESMFold** models for 6,126 of its
85,162 entries even where a good ColabFold model exists, and for this benchmark the loss is badly non-random:
papillomavirus E1 would have fallen from 60 proteins to 2, and rhabdovirus G would have lost 50 of 162. Taking
the deposit at face value would have produced a quietly distorted benchmark. `build_benchmark.py` fetches
those 217 ColabFold models individually from the Viro3D API and never substitutes ESMFold 3Di — ESMFold
reaches pLDDT >= 0.7 on under 1.2% of residues for viral proteins
([esmfold_check](../esmfold_check/README.md)).

Amino-acid sequences are read from the structure databases rather than from metadata, so sequence and 3Di
lengths agree by construction.

## Validation against the earlier per-family analyses

Kept here rather than in the notebook, which is deliberately standalone — it refers to no other analysis and
computes every number it shows.

Scoring the same four families with the unified code reproduces what the separate notebooks reported, to
within **0.004 on AUC and 0.002 on sensitivity for most arms**. Three deviate further, the largest being
rhabdovirus ESM3Di sensitivity at +0.018. The reasons are known:

- **217 reference structures had to be re-fetched** rather than reused, because the deposited database carries
  only ESMFold models for them. Re-fetched ColabFold models are not guaranteed byte-identical to the files the
  earlier runs used, and since they also serve as the negatives every method is scored against, a small change
  there moves every arm slightly.
- **11 of 1,923 sequences differ** between the deposited structure database and the metadata, typically by one
  residue.
- **Sensitivity to the first false positive is fragile by construction** — one hit decides a query. The largest
  deviation, rhabdovirus M, is a class whose false positives are overwhelmingly M-against-G, so a small shift
  in a few G predictions moves many M queries at once.

No per-protein conclusion changes: the same classes carry the deficit, in the same order, under all three
metrics. Exact reproduction is not attainable while the reference structures differ, so it is not claimed.

One further difference by design: identity for the detection-by-identity panels is taken from the
structure-derived alignment for **every** family and method. Three of the four earlier analyses did the same;
the Flaviviridae one used MAFFT identity, so that panel does not match its earlier counterpart.

## Limitations

Every protein is from a curated ICTV exemplar species, so the set is enriched for well-studied, well-folded
proteins relative to metagenomic data. The reference structures are themselves predictions, so the ceiling is
not a true ceiling. Most exemplars are probably in BFVD, ESM3Di's training set, and that overlap has never
been measured — absolute values are therefore likely optimistic, though the comparison between methods is not
affected by it. Phenuiviridae is not included: its selection logic exists in
`../phylogeny/viro3d/prepare_viro3d.py` but no selection file was carried over.

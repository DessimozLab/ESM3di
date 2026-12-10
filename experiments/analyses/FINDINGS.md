# Findings register (2026-11-26 to 2026-12-07)

One row per question investigated in this period. Each entry states the question, the result, where the
analysis lives, and how much the result supports an answer. Interpretation and recommendations are kept out;
they are in [retraining_design/DECISION.md](retraining_design/DECISION.md).

Confidence is stated as **high** (replicated or verified against an independent check), **moderate** (single
well-controlled measurement), or **low** (suggestive, confounded, or underpowered).

---

## 1. Is the distant-homologue deficit specific to *Riboviria*?

**Folder:** [phylogeny/viro3d](phylogeny/viro3d/README.md)

Two families from new realms were screened. *Papillomaviridae* (*Monodnaviria*) failed the pre-registered
go/no-go: median identity between genera 32%, structure-3Di sensitivity 0.988 (saturated). *Orthoherpesviridae*
(*Duplodnaviria*) passed marginally (27%, 0.922) and was evaluated: 385 proteins, 8 core proteins.

| | distant AUC | sensitivity to 1st FP | other-protein pairs E<1e-3 |
|---|---|---|---|
| ColabFold 3Di | 0.967 | 0.922 | 0 |
| ESM3Di | 0.956 | 0.914 | 67 |
| ProstT5 | 0.963 | 0.909 | 7 |
| MMseqs2 | 0.938 | 0.897 | 0 |

Seven of eight proteins reach sensitivity 1.000 for every 3Di method. The exception, the 114-residue small
capsid protein, also defeats structure-derived 3Di (0.341 against ESM3Di's 0.281).

**Confidence: low for the absence of a deficit.** The benchmark is near-saturated, so it excludes a large
*Duplodnaviria*-specific deficit but not a modest one. *Monodnaviria* remains untested. Labels for this family
rest on functional annotation alone, since herpesvirus gene order is rearranged between subfamilies.

## 2. What produces ESM3Di's spurious cross-protein hits?

**Folder:** [composition_bias](composition_bias/README.md)

The hypothesis tested was that false-positive alignments are built from coil-coil columns. They are not: in the
*Rhabdoviridae* they score 3.86 per aligned column against 2.77 for ESM3Di's own true detections, and only 34%
of their score comes from coil-coil columns. All false positives are two specific protein pairs — 62 of 62 in
the *Flaviviridae* are E0 against E2, 239 of 245 in the *Rhabdoviridae* are M against G.

The mechanism is alignment **length**. Score per aligned column is near-identical across methods (2.6–2.9);
what differs is how far Foldseek extends alignments between unrelated proteins, which inflates the
non-homologous background bitscore **7.1x / 2.0x / 1.4x** across the three families.

**Confidence: high.** The mechanism was confirmed independently by the gap-penalty sweep (finding 4): raising
the gap cost, which truncates extended alignments, removes most of the false positives.

## 3. Does the coil collapse or the entropy deficit explain the search gap?

**Folder:** [composition_bias](composition_bias/README.md)

Spearman correlation with the per-class gap, across 13 protein classes: coil excess +0.19, coil-run excess
+0.09, entropy deficit +0.72, alignment recovery −0.94. The entropy correlation does not survive the family
confound — within the *Rhabdoviridae* it is **−0.40**, and N, G and M share an entropy deficit of 0.90 while
their gaps are 0.002, 0.004 and 0.422.

Low-complexity masking removes every false positive but costs 0.07–0.08 sensitivity. A position-randomised
control (same block sizes, random locations) removes fewer residues and loses more sensitivity, so coil runs
are the least informative part of the string without being uninformative.

**Confidence: high** that neither coil collapse nor entropy deficit explains the gap, and that masking is a
trade rather than a fix.

## 4. Is the Foldseek scoring model mis-specified for predicted 3Di, and does it cost sensitivity?

**Folder:** [substitution_matrix](substitution_matrix/README.md)

The substitution matrix, background frequencies and lambda were re-estimated from ESM3Di's own output, with
residue correspondences taken from structure alignments. The estimator was validated first: applied to
structure 3Di it reproduces Foldseek's shipped matrix at **Pearson 0.961**.

The refitted matrix differs substantially (Pearson 0.76–0.84 against Foldseek's, coil self-score D–D falling
from 4 to 1–3), but gap-set mean sensitivity goes **0.395 (default) → 0.372 (leave-one-family-out) → 0.384
(pooled, a leaky upper bound)**. A gap-penalty sweep over 10/12/14/16 confirms the null is not an artifact of
unscaled penalties: for the refitted matrix, sensitivity falls monotonically as gap-open rises.

Separately, per-state homologue reproducibility measured without a background term is level between methods
(frequency-weighted 0.608 for ESM3Di against 0.617 for structures); the refitted matrix's raised diagonal is a
log-odds consequence of ESM3Di's concentrated state distribution, not a consistency difference.

**Confidence: high** that the scoring-model mismatch is real and costs no sensitivity.

## 5. Does raising the Foldseek gap-open penalty help?

**Folder:** [substitution_matrix](substitution_matrix/README.md)

On the stock matrix, `--gap-open 12` cuts spurious cross-protein hits from **135 to 46** (*Rhabdoviridae*) and
**39 to 11** (*Flaviviridae*) with sensitivity changing by −0.000 and −0.001. At gap-open 14: 16 and 3 false
positives, for −0.004 and −0.002.

Checked on SCOPe (full 15,966-domain viral set, corrected labels): family sensitivity unchanged, superfamily
−0.0015, both inside the 0.01 regression guard.

**Confidence: high** within the tested benchmarks. Not tested outside viral proteins.

## 6. Can the frozen backbone representation express the gap-set proteins' 3Di?

**Folder: missing.** `capacity_probe/` was created during this period and is no longer present in the
repository; the code (`probe.py`, `probe_control.py`) and result files are gone. The numbers below survive only
in [retraining_design/DECISION.md](retraining_design/DECISION.md) and are not reproducible from tracked files.

A head trained on frozen ESM C 300M embeddings and scored on the *same* proteins reached 0.977 (gap set) and
0.982 (guard set), which initially appeared to exclude capacity as the constraint. **A control overturned
this:** the identical head reaches 0.884 on labels shuffled within each protein, so selectivity is only
**+0.103** and the fitted figure was largely memorisation.

With a held-out split by genus and the control task, held-out accuracy is **0.340 (gap set) against 0.484
(guard set)**, over a marginal baseline of 0.205 — decodability above baseline of +0.135 against +0.279.

**Confidence: high** that the original claim was an artifact. **Moderate** that the representation carries
roughly half the decodable structure for the failing proteins. The result cannot distinguish "the 300M
representation is too weak" from "the information is not in the single sequence".

## 7. Does ESMFold recover the folds ESM3Di fails on?

**Folder:** [esmfold_check](esmfold_check/README.md)

40 proteins, 10 each from two classes ESM3Di fails on and two it handles. ESMFold reaches pLDDT ≥ 0.7 on
**0.6% / 1.2% / 0.8%** of residues for flavivirus E2, rhabdovirus M and rhabdovirus N, and 46.1% for
picornavirus VP1. Per-residue 3Di agreement with the reference: ESMFold 0.274 / 0.236 / 0.284 / 0.547 against
ESM3Di's 0.354 / 0.389 / 0.375 / 0.549.

**Confidence: high that the test is uninformative for its intended purpose.** ESMFold's failure pattern does
not match ESM3Di's — it fails equally on rhabdovirus N, which ESM3Di handles at 0.995 search sensitivity — so
the failures reflect ESMFold's viral coverage, not a single-sequence information limit.

**Side finding, confidence moderate** (n = 40, per-residue agreement only, no search benchmark): ESM3Di
outperforms a 3B general-purpose single-sequence structure predictor on viral proteins.

## 8. Does native polyprotein context improve the flavivirus glycoprotein predictions?

**Folder:** [polyprotein_context](polyprotein_context/README.md)

113 benchmark glycoproteins were matched as exact substrings into reconstructed flavivirus polyproteins and
predicted with 0, 100, 250, 500 flanking residues and the whole polyprotein (~3,400 residues).

Agreement with the reference is **flat: 0.3919 → 0.3920 → 0.3885 → 0.3898 → 0.3888**. Coil over-prediction does
fall with context (E 0.474 → 0.410, E1 0.317 → 0.284, E2 0.529 → 0.513).

**Confidence: high** that the inference-side context mismatch is not a cause. This leaves the training-side
question — that BFVD labels for these families are low-confidence polyprotein fragments — untested.

## 9. Is the viral MLM backbone genuine, and does viral pretraining help?

**Folder:** [retraining_design](retraining_design/README.md)

`/scratch/fweikert/MLM_only` holds `mlm_bfvd_esmpp_small_fixed`. All 308 tensors differ from stock
`Synthyra/ESMplusplus_small` (median relative change 2.9%), so unlike the historical `esm3di_from_mlm`
checkpoints it did receive MLM weights. It has no LoRA adapter and no 3Di head, so it cannot be evaluated on
the 3Di suite.

Masked-token accuracy against stock, 200 proteins per family: *Flaviviridae* 0.113 → 0.134, *Rhabdoviridae*
0.119 → 0.125, *Picornaviridae* 0.220 → 0.302.

**Confidence: high** that the checkpoint is genuine and that the gain is concentrated in the family where
ESM3Di already performs well. Note the recipe used an effective batch of 4 sequences with no gradient
accumulation, so convergence is not established.

## 10. Why does the viral SCOPe subset contain only 18 superfamilies?

**Folder:** [benchmarks/quality](../../benchmarks/quality/README.md)

A parsing defect. The sccs string (`a.1.1.1`) was split and fields 1, 2, 3 kept as fold / superfamily / family,
but those are indices **relative to the parent**, so `a.1.1.1` and `b.1.1.1` compare as identical at all three
levels. Across SCOPe: 403 distinct fold indices against 1,485 real folds, 64 against 2,368 superfamilies, 88
against 5,431 families.

Re-scored with globally unique labels on the 4,000-domain subset: family 0.9093 → 0.9201, superfamily
**0.3923 → 0.4801**, fold 0.0039 → 0.0043.

On the full 15,966-domain set with corrected labels: ESM3Di 0.9022 / 0.4312 / 0.0052; Foldseek on structures
0.9238 / 0.4632 / 0.0125. The published superfamily gap of −0.006 becomes **−0.032**.

**Confidence: high.** Verified by direct inspection of the parsed fields and by scoring both label schemes on
identical alignments.

## 11. Why did two SCOPe runs give different numbers?

**Folder:** [substitution_matrix](substitution_matrix/README.md) (`rescore_scope.py`)

Scored on identical domains, two independent runs agree to four decimals (0.9201 / 0.4801 / 0.0043 against
0.9201 / 0.4800 / 0.0043). The entire discrepancy is the **domain set**: a 4,000-domain random subset used by
the tau-sweep work against the full 15,966 used by `scope_family.ipynb`.

Sensitivity up to the first false positive is not scale-invariant — more targets means more chances of an early
false positive — so values are comparable only at fixed database size.

**Confidence: high.**

## 12. Does the SCOPe metric choice change the picture?

**Folder:** [benchmarks/quality](../../benchmarks/quality/README.md), [substitution_matrix](substitution_matrix/README.md)

Averaging within each group before averaging across groups (viral SCOPe group sizes span 2 to 1,616):

| superfamily | per-query | group-balanced | ROC AUC | AUPRC |
|---|---|---|---|---|
| Foldseek (structures) | 0.4632 | 0.2148 | 0.9459 | 0.7819 |
| ESM3Di | 0.4312 | 0.1944 | 0.9370 | 0.7600 |
| ProstT5 | 0.4196 | 0.1863 | 0.9181 | 0.7227 |
| MMseqs2 | 0.2780 | 0.1151 | 0.7557 | 0.4279 |

Family-level figures barely move under balancing; superfamily roughly halves. At fold level, sensitivity up to
the first false positive is near zero for every method (ESM3Di 0.005, structures 0.013) while ROC AUC is far
above chance (ESM3Di 0.676, structures 0.712, ProstT5 0.681, MMseqs2 0.514).

The method ranking is unchanged at every level and under every metric, except at fold level where ProstT5
exceeds ESM3Di on AUPRC (0.251 against 0.206).

**Confidence: high.** All four methods scored on identical query sets.

## 13. Is ESM3Di more complementary to profile search than ProstT5?

**Folder:** [profile_search](profile_search/README.md) (`profile_union.py`)

| | ESM3Di − ProstT5, standalone | ESM3Di − ProstT5, both unioned with jackhmmer |
|---|---|---|
| *Flaviviridae* | +0.0288 [0.0136, 0.0445] | **−0.0016 [−0.0075, +0.0049]** |
| *Rhabdoviridae* | +0.0355 [0.0241, 0.0504] | **+0.0066 [0.0010, 0.0136]** |

Marginal gain over jackhmmer alone is near-identical for the two predictors: *Flaviviridae* +0.0367 (ESM3Di)
against +0.0383 (ProstT5); *Rhabdoviridae* +0.0353 against +0.0287. Structure 3Di unioned with jackhmmer
reaches 0.9926 and 0.9877.

**Confidence: high for the AUC result** (200 bootstrap replicates; the harness reproduces all previously
published arms exactly). **Not established for sensitivity:** ESM3Di's union remains ahead on sensitivity to
the first false positive (0.794 against 0.748; 0.812 against 0.776) and that difference was not bootstrapped.
ESM3Di's union also carries more false positives (131 / 141 against 114 / 10).

**Scope limit:** jackhmmer iterated against the benchmark set itself — 626 and 578 sequences in which every
protein has many relatives. The result characterises a dense, closed-world profile search.

## 14. What does the profile arm cost?

**Folder:** [profile_search](profile_search/README.md)

Measured: **3.42 s per query** against a 626-sequence database, 3 iterations, `--max`, one core — roughly 190k
residues/s. HMMER's cost is linear in database residues.

For comparison, measured elsewhere in the project: ESM3Di 105 seq/s, ProstT5 20.8 seq/s, ColabFold without MSA
0.084 seq/s.

**Confidence: high for the measurement.** Extrapolations to UniRef-scale databases are arithmetic from the
linear-scaling property, not measured.

## 15. Is the polyprotein cleavage-site predictor usable, and do ESM3Di embeddings beat stock?

**Folder:** [polyprotein_cut](polyprotein_cut/README.md) — existing results, re-read in this period; no new
analysis was run.

Leave-one-genus-out across four Amarillovirales genera, ESM3Di embeddings + FFN head: ROC AUC 0.867–0.913,
**average precision for exact sites 0.078–0.148**, AP at ±5 residues 0.113–0.200, top-10 site recovery
0.261–0.577. Positive rate is 0.18–0.34%.

ESM3Di against stock ESM++ of the same size, across the four folds:

| metric | folds positive | folds exceeding replicate SD | mean delta |
|---|---|---|---|
| ROC AUC | **4/4** | **4/4** | +0.042 |
| AP strict | 2/4 | 1/4 | +0.008 |
| AP ±2 | 3/4 | 1/4 | +0.014 |
| AP ±5 | 3/4 | 1/4 | +0.020 |
| top-10 recovery | 3/4 | 1/4 | +0.046 |

**Confidence: high** that exact-site precision is currently low, and that ROC AUC is the only metric showing a
consistent above-noise advantage for ESM3Di embeddings. **Low** that the precision figure represents a ceiling:
the training set is ~86 polyproteins, hyperparameters were deliberately fixed for a controlled embedding
comparison, and leave-one-genus-out is close to the hardest available split. The comparison is at fixed model
size and says nothing about viral fine-tuning versus a larger general encoder.

## 16. Do ESM3Di trees differ from AlphaFold2 trees on the gap-set proteins?

**Folder:** [phylogeny/flaviviridae](phylogeny/flaviviridae), [phylogeny](phylogeny/README.md) — existing
results, surfaced in this period; no new analysis was run.

Monophyly fraction, ESM3Di against AlphaFold2: E 0.866 / 0.878, E1 0.952 / 0.931, E2 0.957 / 0.957, combined
E/E1/E2 tree **0.890 / 0.784**. Root-to-tip CV (lower is more clock-like) is lower for ESM3Di in all cases.
The paired jackknife finds **no significant difference on any protein**, all Holm-corrected p = 1.0.

Separately, the *Filoviridae* jackknife comparing ESM3Di against ProstT5 trees found no significant difference
with large replicate spread.

**Confidence: moderate-to-high** that per-protein tree quality is indistinguishable between ESM3Di and
AlphaFold2 on these proteins. **Low** for the combined-tree difference of 0.890 against 0.784, which has no
resampling estimate. Monophyly is near ceiling (0.93–0.98) for E1 and E2, limiting what the metric can
discriminate.

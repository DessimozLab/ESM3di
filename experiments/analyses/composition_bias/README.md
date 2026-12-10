# Composition bias in predicted 3Di: where ESM3Di's spurious hits come from

**Question.** ESM3Di reports significant hits (E < 1e-3) between pairs of proteins that are different proteins
— the negative set of the distant-homologue benchmarks: 38 in the *Flaviviridae*, 135 in the *Rhabdoviridae*,
67 in the *Orthoherpesviridae*, against **0** for 3Di derived from ColabFold/AlphaFold2 structures and 22 / 4 / 7
for ProstT5 ([phylogeny/viro3d](../phylogeny/viro3d/README.md)). It is the one metric on which ESM3Di is
consistently the worst 3Di method. Is that an independent defect, or a symptom of its collapse onto the coil
state?

The comparison is unusually clean: all methods ran with identical settings (`--exhaustive-search
--alignment-type 2 -e inf`) on the **same amino-acid sequences**, so the amino-acid track is held fixed and the
difference is attributable to the 3Di track alone.

**Notebook:** [composition_bias.ipynb](composition_bias.ipynb) (executed 2026-11-30). Scripts, in order:
[composition_check.py](composition_check.py) (characterise the alignments and the predicted strings),
[mask_and_rescore.py](mask_and_rescore.py) (mask, re-search, re-score),
[mask_control.py](mask_control.py) (position-randomised control),
[calibration_free.py](calibration_free.py). Inputs are the cached all-vs-all alignments of
[searchability](../searchability/README.md) and the benchmark Foldseek databases; intermediates go to
`/scratch/fweikert/composition` (not tracked). Figure: `figures/composition_bias.{pdf,png}`.

## Results (2026-11-30)

**The hypothesis — that the false-positive alignments are built out of coil-coil columns — is wrong.** In the
*Rhabdoviridae* they score **3.86 per aligned column against 2.77 for ESM3Di's own true distant-homologue
detections**: the spurious hits score *higher* per column than the real ones, and only a third of their score
comes from coil-coil columns (0.336 against 0.286 for true detections). In the *Flaviviridae* they are not
distinguished from the non-significant background by coil content at all (0.502 against 0.475); what
distinguishes them is length (263 columns against 118).

They are also not scattered: all 62 directed *Flaviviridae* false positives are E0 against E2, and 239 of 245
in the *Rhabdoviridae* are M against G.

**The mechanism is alignment length, acting on the whole background distribution.** Over all non-homologous
pairs the score per aligned column is nearly identical across methods (2.6–2.9); what differs is how far
Foldseek can extend an alignment between unrelated proteins.

| non-homologous pairs | mean aligned columns | mean bitscore | inflation |
|---|---|---|---|
| *Flaviviridae* structures / ESM3Di | 65 / 118 | 5.6 / 40.1 | **7.1x** |
| *Rhabdoviridae* structures / ESM3Di | 62 / 88 | 12.0 / 24.1 | **2.0x** |
| *Picornaviridae* structures / ESM3Di | 32 / 36 | 5.6 / 8.0 | 1.4x |

Foldseek's E-value statistics assume the composition of real 3Di, so they are anti-conservative for ESM3Di
output, and the tail of the inflated background crosses E < 1e-3. The false positives are a **calibration**
symptom.

**Masking is a trade, not a fix.** Replacing low-complexity stretches with `X` and re-searching (the baseline
row reproduces the published benchmark numbers exactly, validating the harness):

| | masked | distant AUC | sensitivity to 1st FP | other-protein pairs E<1e-3 |
|---|---|---|---|---|
| *Rhabdoviridae* baseline | 0% | 0.951 | 0.735 | 135 |
| *Rhabdoviridae* mask coil runs >= 8 | 22.0% | 0.933 | 0.675 | 1 |
| *Rhabdoviridae* mask coil runs >= 5 | 33.6% | 0.921 | 0.653 | 0 |
| *Rhabdoviridae* mask **random** blocks, matched sizes | 28.7% | 0.920 | 0.642 | 2 |
| *Flaviviridae* baseline | 0% | 0.875 | 0.462 | 39 |
| *Flaviviridae* mask coil runs >= 5 | 40.6% | 0.837 | 0.392 | 0 |
| *Flaviviridae* mask **random** blocks, matched sizes | 33.9% | 0.812 | 0.330 | 0 |

Every false positive goes, at a cost of 0.07–0.08 sensitivity. The position-randomised control shows how to
read that cost: targeted masking removes **more** residues and loses **less** sensitivity than random masking,
so coil runs are the least informative part of the string — but not uninformative. The loss falls on proteins
where ESM3Di already works (rhabdovirus N and G, picornavirus 3C/3D), while rhabdovirus M and P barely move.

**Calibration-free comparison.** Thresholding each method by its own non-homologous background (99.9th
percentile) removes the E-value issue entirely:

| | threshold (bits) | distant homologues recovered |
|---|---|---|
| *Flaviviridae* structures / ESM3Di | 35 / 181 | **79.9%** / 40.7% |
| *Rhabdoviridae* structures / ESM3Di | 105 / 167 | **94.7%** / 75.6% |
| *Picornaviridae* structures / ESM3Di | 65 / 70 | 74.6% / 73.7% |

## Does the miscalibration distort the benchmark?

Foldseek predicts the extreme-value (Gumbel) parameters with a small neural network from query properties,
fitted on **real structure-derived 3Di**. ESM3Di's output is out of distribution for it — state entropy 2.0–2.6
bits against 3.2–3.8, coil fraction 0.30–0.51 against 0.14–0.20 — so the predicted parameters are
extrapolations. The reported E-values are therefore wrong, which is a genuine defect of the shipped tool.

Whether that also corrupts the benchmark is a separate question, since sensitivity and AUC are *ranking*
measures. Re-scoring every method by raw bitscore instead of E-value ([ranking_check.py](ranking_check.py),
[results/ranking_evalue_vs_bits.csv](results/ranking_evalue_vs_bits.csv)):

| sensitivity to 1st FP | ESM3Di, E-value | ESM3Di, bitscore | structures, E-value | structures, bitscore | gap change |
|---|---|---|---|---|---|
| *Flaviviridae* | 0.462 | 0.444 | 0.848 | 0.813 | −0.017 |
| *Rhabdoviridae* | 0.735 | 0.728 | 0.943 | 0.941 | +0.006 |
| *Picornaviridae* | 0.764 | 0.755 | 0.773 | 0.766 | +0.001 |

**The ranking is not distorted.** E-values help both methods (useful length normalisation), and they help the
structure-derived reference *more* than ESM3Di in the *Flaviviridae*. The measured gap moves by at most 0.017 —
about 4% — and not consistently in either direction: it narrows in the *Flaviviridae* and widens marginally in
the *Rhabdoviridae* (+0.006) and *Picornaviridae* (+0.001). Rankings disagree per query (58% of *Flaviviridae*
queries) but cancel in aggregate.

**One published number is affected.** "Distant homologues detected at E < 1e-3" *is* threshold-based, so
ESM3Di's anti-conservative E-values flatter it: the *Rhabdoviridae* table reports 72.2% against 85.9% (13.7 pp),
while the threshold-free comparison gives 75.6% against 94.7% (19.1 pp). The detection percentages in the
benchmark tables **understate** the deficit.

## Is the entropy deficit the cause of the search gap?

The argument to test: ESM3Di's output is compressed relative to real 3Di, every component of the Foldseek
toolchain was fitted on real-3Di statistics, so a model whose output were distributed more like the reference
would fix the deficit at source. [entropy_vs_gap.py](entropy_vs_gap.py),
[results/entropy_vs_gap.csv](results/entropy_vs_gap.csv).

| predictor | pooled (13 classes) | *Flaviviridae* | *Picornaviridae* | *Rhabdoviridae* |
|---|---|---|---|---|
| entropy deficit (reference − ESM3Di) | +0.722 | +0.50 | +0.54 | **−0.40** |
| coil excess | +0.187 | | | |
| coil-run excess | +0.092 | | | |
| alignment recovery | **−0.943** | −0.50 | −0.78 | **−1.00** |

Spearman against the gap. The pooled +0.72 for the entropy deficit looks supportive but **does not survive the
family confound**: the *Flaviviridae* happen to have both the largest entropy deficits and the largest gaps, and
within the *Rhabdoviridae* — the family where the gap varies most — the correlation is *negative*.

The clean counterexample is in those four rhabdovirus proteins. N, G and M have entropy deficits of **0.896,
0.911 and 0.904** — indistinguishable — and gaps of **0.002, 0.004 and 0.422**. P has the *smallest* entropy
deficit of the four (0.603) and the *largest* gap (0.597). A quantity that is constant across a hundredfold
difference in outcome cannot be the mechanism.

Alignment recovery, by contrast, holds up within family (−1.00 in the *Rhabdoviridae*), as
[searchability](../searchability/README.md) found.

This is consistent with the direct experiment already on record: prior-corrected decoding raised the state
entropy to exactly the reference level (2.57 to 3.74 bits against AlphaFold2's 3.3–3.9) and search did **not**
improve — sensitivity 0.462 to 0.425, with 36x more significant cross-protein pairs
([state_prior_decoding](../state_prior_decoding/README.md)). Matching the output entropy to the reference has
been tried and does not fix downstream search.

**What this does and does not settle.** It rules out output entropy as the *lever*. It does not rule out the
broader distribution-mismatch argument, because E-value recalibration only repairs one component: the
substitution matrix, the gap penalties and the prefilter k-mer statistics were also fitted on real 3Di and are
untouched by it. Testing that needs a substitution matrix refitted from predicted-3Di homologous pairs, rescored
with `--sub-mat`; it is not done here.

## Conclusions

1. **The false-positive count is a threshold artifact and should be dropped as evidence.** Recalibrating the
   E-values removes it at no cost, and because sensitivity up to the first false positive is a *ranking*
   measure, recalibration cannot change that either. It is the weakest, not the strongest, argument for
   retraining.
2. **The inflation and the search gap are the same phenomenon measured two ways.** Where composition is intact
   (*Picornaviridae*) ESM3Di is level with its teacher on both; where it collapses it pays twice, in lost
   signal and in an inflated background.
3. **This closes the last cheap inference-time fix**, alongside prior-corrected decoding
   ([state_prior_decoding](../state_prior_decoding/README.md)) and profile search
   ([profile_search](../profile_search/README.md)). Masking buys nothing at matched background rate
   (*Rhabdoviridae* 75.6% to 72.1%).
4. **Neither the coil collapse nor the entropy deficit explains the search gap.** The coil collapse is severe
   in picornavirus VP1 (coil runs 0.167 against the reference's 0.040), which has no gap and no false
   positives, and *absent* in rhabdovirus P (0.122 against 0.175), which has the largest gap measured
   (Spearman with the gap +0.19 and +0.09). The entropy deficit correlates +0.72 pooled but that is a
   between-family confound: it is −0.40 within the *Rhabdoviridae*, where N, G and M share an entropy deficit
   of 0.90 and have gaps of 0.002, 0.004 and 0.422. Output distribution explains the background inflation and
   the broken E-values; something else explains the gap.

## Limitations

The *Flaviviridae* "false positives" are all E0 against E2, which share class II fusion domains and may be
genuine remote homology ([profile_search](../profile_search/README.md) flags the same caveat), so only the
*Rhabdoviridae* M-against-G case is a clean negative. n is small (62 and 245 directed hits).
*Orthoherpesviridae* is not included because its cached searches do not carry alignment strings. Masks were not
tuned beyond the four variants shown, but the trade is roughly 1:1 at matched background rate, so tuning is
unlikely to change the conclusion.

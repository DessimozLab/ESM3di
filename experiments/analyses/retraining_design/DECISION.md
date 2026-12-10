# Retraining or applications? A synthesis of the evidence (2026-11-30)

Written after the benchmark, decoding, labelling, searchability, profile-baseline and realm-coverage work was
finished, to decide what to spend the next block of compute on. It reads across
[retraining_design](README.md), [EVALUATION.md](EVALUATION.md), [searchability](../searchability/README.md),
[profile_search](../profile_search/README.md), [state_prior_decoding](../state_prior_decoding/README.md),
[training_label_quality](../training_label_quality/README.md),
[phylogeny/viro3d](../phylogeny/viro3d/README.md), [phylogeny](../phylogeny/README.md),
[benchmarks/quality](../../../benchmarks/quality/README.md) and
[benchmarks/speed](../../../benchmarks/speed/README.md).

## Verdict

**Applications first.** The case for ESM3Di that the data already supports is strong, unexploited, and needs no
training; the case for retraining rests on one striking finding that is directly contradicted by another, and
the contradiction can be resolved for a few GPU-hours of *diagnostics* rather than a training program.

Concretely: run the diagnostic sprint below (one item is already done; two of the rest cost no GPU) that gates
any training, put the main effort into the application claims — which are where the project's largest unvalidated
assertions actually sit — and hold the one training experiment worth running (a frozen-backbone probe) until the
sprint says whether the target is learnable from single sequences at all.

## What is settled

| Claim | Status | Evidence |
|---|---|---|
| ESM3Di is far faster than structure prediction | **Established** | 105 seq/s against ColabFold-without-MSA at 0.084 and ProstT5 at 20.8; ~1,250x and ~5x. Against MSA-based ColabFold, the method that actually beats it on quality, the ratio is larger still ([speed](../../../benchmarks/speed/README.md)) |
| ESM3Di beats amino-acid search for distant homologues | **Established** | Every 3Di method beats pairwise MMseqs2 in all four families; picornavirus VP1 at 16% identity: 1.000 against 0.509 |
| ESM3Di beats ProstT5 on viral proteins | **Established** | +0.035 AUC *Rhabdoviridae*, +0.029 *Flaviviridae*, level *Picornaviridae*, +0.008 sensitivity *Orthoherpesviridae*; MetaVR identity 60.3% against 58.0% |
| ESM3Di is at the structure ceiling on most proteins | **Established** | SCOPe viral 0.909/0.392 family/superfamily against real structures' 0.926/0.398; at parity on 6 of 13 benchmarked classes, with 2 more hard for structures too; 7 of 8 *Orthoherpesviridae* classes at exactly 1.000 |
| ESM3Di fails on a specific protein kind | **Established** | Gap set (flavi E/E1/E2, rhabdo M/P) mean sensitivity 0.394 against structures' 0.840 |
| The failure is protein character, not clade | **Supported** | Recurs across *Flaviviridae* and *Rhabdoviridae*, absent in *Picornaviridae* and *Orthoherpesviridae* (a different realm and fold inventory). Weak on the absence side: the herpes benchmark is near-saturated, and *Monodnaviria* is untested because *Papillomaviridae* failed the screen |
| Decoding is not the fix | **Ruled out** | tau sweep: entropy reaches the structures' but sensitivity does not move (0.462 to 0.464), with 6x more cross-protein hits |
| Profile search on predicted 3Di is not the fix | **Ruled out** | Actively harmful: 93% of different-protein pairs significant after 2 iterations, AUC 0.868 to 0.714 |
| Cleaner labels are not the fix | **Ruled out** | Where labels are near-perfect (identity >= 98%, both pLDDT >= 90, label = AF2 at 0.88), ESM3Di still matches only 37% |
| Extending BFVD v2 with v3 is not the fix | **Ruled out** | 5.5% of v3 is novel but 76% of that is short *Duplodnaviria* phage proteins (median 92 aa); *Flaviviridae* 0.1% novel, *Riboviria* 1.5% |
| MSA depth explains the gap | **Null** | Spearman +0.069 within class; rhabdovirus G has a shallower MSA than M and no gap |
| Low-complexity masking of predicted 3Di is a fix | **Ruled out** | Removes every false positive but costs 0.07-0.08 sensitivity, and buys nothing at matched background rate ([composition_bias](../composition_bias/README.md)) |
| The spurious cross-protein hits are independent evidence | **Refuted** | A calibration artifact: coil collapse doubles the length of alignments between unrelated proteins, inflating the non-homologous background bitscore 7.1x / 2.0x / 1.4x, so Foldseek's E-values are anti-conservative. Recalibration removes them at no cost and changes nothing else |
| The coil collapse explains the search gap | **Refuted** | Severe in picornavirus VP1 (no gap, no false positives) and absent in rhabdovirus P (largest gap measured). Neither necessary nor sufficient |
| Per-residue identity is the right objective/metric | **Refuted** | Alignment recovery correlates -0.95 with the gap, identity -0.45, and identity inverts in 3 of 13 classes |

## The two findings that decide it

Everything else is downstream of these two, and they point in opposite directions.

### For training: the pLDDT inversion

ESM3Di's accuracy against its own BFVD v2 training labels, by label confidence
([training_label_quality](../training_label_quality/README.md)):

| BFVD pLDDT | random BFVD entries | glycoprotein-matched entries |
|---|---|---|
| < 50 | 0.469 | 0.463 |
| 50-70 | 0.522 | 0.459 |
| 70-90 | 0.561 | 0.418 |
| >= 90 | **0.608** | **0.391** |

On ordinary training data accuracy rises with label confidence, as it must. On the gap-set proteins it *falls*.
A model that does worse where its supervision is better is not simply short of data. Supporting this: the true
3Di state is outside the model's top three in 60-70% of coil-collapsed confident residues, with p(true) ~ 0.08
against p(coil) ~ 0.31 — the information is absent from the representation, not merely mis-ranked by the
decoder, which is also why the tau sweep could not recover it. Train and validation loss are nearly equal
(1.25 / 1.30), so this is a specific blind spot, not general underfitting.

This is the single strongest argument for a training intervention anywhere in the record.

### Against training: suggestive, but confounded

On the 626 *Flaviviridae* glycoproteins:

| | agreement with AF2 3Di |
|---|---|
| ESM3Di | 0.387 |
| ProstT5 | 0.345 |
| **ESM3Di with ProstT5** | **0.653** |

ProstT5 is ~10x the parameters, trained on a different and much larger structure set (AFDB rather than BFVD),
with a different architecture and objective. It does *worse* on these proteins, and the two models agree with
each other far more than either agrees with the MSA-based reference. That is the signature of a shared
single-sequence ceiling rather than a capacity or data shortfall.

**This is weaker evidence than it looks, and weaker than an earlier draft of this document claimed.** The
comparison confounds three variables at once — scale, architecture/objective, and *training domain*. ProstT5
is general-purpose and AFDB is overwhelmingly non-viral, so "a general model with little viral data does
badly on viral glycoproteins" says nothing about what a larger *viral* model would do, which is precisely the
variable a retraining experiment changes. The convergence also has a second reading that fits equally well:
both models may be ignorant of these folds and hedging to the same coil-heavy default — a shared-ignorance
signature rather than a shared-ceiling one. Treat this as suggestive only, pending the clean control in
Track 1d.

What survives independent of ProstT5 is narrower: **jackhmmer beats the AF2 structures** on flavivirus E1 and
E2 (0.897 and 0.824 against 0.761 and 0.808). That establishes that profiles already solve those two proteins,
so the marginal *application* value of fixing them in ESM3Di is low. It does **not** establish that a
single-sequence model could not learn their folds -- a priorities argument, not a feasibility one.

### Reconciling them

Both are true, so the gap set has a learnable and an unlearnable component, and the five proteins are not alike:

| Protein | ESM3Di | ProstT5 | jackhmmer | structures | reading |
|---|---|---|---|---|---|
| rhabdo M | 0.563 | 0.176 | 0.790 | 0.985 | **Clear headroom.** ESM3Di is already 3x ProstT5, so single-sequence models vary hugely here; the ceiling is not the binding constraint |
| flavi E1 | 0.454 | — | 0.897 | 0.761 | Some headroom, but profiles beat structures: largely MSA-resident signal |
| flavi E | 0.759 | — | 0.484 | 0.949 | Modest gap, and ESM3Di already beats profiles |
| flavi E2 | 0.094 | — | 0.824 | 0.808 | Both 3Di models fail, profiles match structures: likely MSA-resident |
| rhabdo P | 0.101 | 0.100 | 0.136 | 0.698 | Largely disordered phosphoprotein; everything fails, structures included. Not a target |

So the realistically reachable part of the gap set is **rhabdovirus M, part of flavivirus E1, and a little of E**
— not the 0.394 to 0.840 span the gap-set mean implies. Whether E2 and P are reachable at all is exactly what Track 1d
decides; until it reports, the 0.63 bar in [EVALUATION.md](EVALUATION.md) should be treated as unvalidated
rather than as a target.

## Why applications are the better place for the next block of effort

1. **The strongest result in the project has not been exploited.** ESM3Di and jackhmmer succeed on *different*
   proteins, and their union recovers nearly all of the structure performance:

   | | *Flaviviridae* AUC | *Rhabdoviridae* AUC |
   |---|---|---|
   | structure 3Di | 0.976 | 0.986 |
   | **ESM3Di or jackhmmer** | **0.959** | **0.965** |
   | ESM3Di | 0.875 | 0.951 |
   | jackhmmer | 0.923 | 0.929 |

   That is structure-level distant-homologue detection without structures, at a cost dominated by one pairwise
   Foldseek search. It is measured, it is reproducible, and it needs no training. It is also the honest framing
   the record supports: complementarity with profile search plus speed, not replacement.

2. **The project's largest unvalidated claims are on the application side, not the training side.** The
   metagenomic structural trees are Figure 2c, and their own README states that no biological benchmark result
   is tracked and that the workflow's presence "is not evidence that it outperforms another alignment or tree
   inference method". The *Filoviridae* jackknife found no significant difference between ESM3Di and ProstT5
   trees, with large replicate spread, and was left out of the paper. The tree application therefore rests on
   figures that look right rather than on a measured advantage. That is a bigger hole than anything retraining
   would close.

3. **Scale is the demonstrated niche, and it is untested at scale.** The user's own earlier framing is the
   correct one: a fast PLM is worth using where structure prediction is infeasible. At 1,250x, the regime is
   virome- and metagenome-scale annotation, where AF2 is simply not an option and where the measured parity
   (SCOPe, 6 of 13 classes, 7 of 8 herpes classes) holds. No benchmark in the record operates in that regime.

4. **The failure mode is now precisely bounded, which is a publishable scope statement.** "Small,
   fast-evolving or partly disordered viral proteins, where single-sequence prediction fails for ProstT5 too"
   is a defensible limitation. The current README scope note is vaguer than the evidence now permits.

5. **Benchmark construction has hit diminishing returns.** Four of six screened Viro3D families failed the
   go/no-go because their genera are not divergent enough. The two that passed agreed with each other. More
   families will mostly buy more saturated benchmarks.

## Recommended plan

### Track 1 — diagnostic sprint, gates everything else (1c done; 1a and 1b need no GPU)

**1a. Resolve the MLM provenance of the released model. Zero compute, one question.**
The released default is `cactuskid13/ESM3di_Small_MLM_3di`, but the repo documents repeatedly that checkpoints
named `esm3di_from_mlm` *did not load the MLM backbone weights*. If the shipped model is in fact effectively
3Di-only, then viral continued pretraining — the most direct remedy for a coverage deficit — has never been in
the released model, and the single evaluation that dismissed it
([README section 1](README.md)) used per-residue identity and same-protein bitscore, both now known to be
uninformative about search (Spearman -0.45 and -0.51 against the gap). This one answer reframes the whole
retraining question and costs nothing but asking.

**1b. Evaluate the two existing MLM checkpoints on the suite. ~20 minutes, no training.**
`esm3di_from_mlm/epoch_5.pt` and `esm3di_from_mlm_fixed/epoch_5.pt` through
[evaluate_checkpoint.py](evaluate_checkpoint.py), which now reproduces the published per-protein sensitivities
(exact for 10 of 13 classes, within 0.001 for the three *Flaviviridae*). Blocked only on copying two files from
`/home/dmoi/projects/ESM3di`. This is the highest information-per-FLOP item in the entire list: it tests a real
training intervention with zero training. If MLM initialisation moves the gap set, there is a training direction
with evidence behind it. If it does not, MLM is closed properly this time, on the right metric.

**1c. Are the spurious cross-protein hits a composition artifact? DONE 2026-11-30**
([composition_bias](../composition_bias/README.md)). **Yes, and the finding removes them from the argument.**
The false-positive alignments are not themselves coil-dominated — in the *Rhabdoviridae* they score 3.86 per
aligned column against 2.77 for ESM3Di's own true detections. The mechanism is alignment *length*: score per
column is near-identical across methods, but coil collapse lets Foldseek extend alignments between unrelated
proteins roughly twice as far, inflating the non-homologous background bitscore 7.1x / 2.0x / 1.4x across the
three families. Foldseek's E-value statistics assume real-3Di composition, so they are anti-conservative and
the inflated tail crosses E < 1e-3.

Three consequences. (i) **The false-positive count is a threshold artifact and carries no independent
information** — recalibration removes it at no cost, and cannot change sensitivity to the first false positive,
which is rank-based. (ii) **Low-complexity masking is a trade, not a fix**: it removes every false positive but
costs 0.07-0.08 sensitivity, the loss falls on proteins where ESM3Di already works, and at matched background
rate it buys nothing (*Rhabdoviridae* 75.6% to 72.1%). That closes the last cheap inference-time fix.
(iii) **The coil collapse does not explain the search gap** — severe in picornavirus VP1, which has no gap, and
absent in rhabdovirus P, which has the largest gap measured.

It also produced a better statement of the deficit than the benchmarks' own, because it does not depend on an
E-value threshold. Thresholding each method by its own non-homologous background: ESM3Di recovers 40.7% of
distant homologues against the structures' 79.9% (*Flaviviridae*), 75.6% against 94.7% (*Rhabdoviridae*), and
73.7% against 74.6% (*Picornaviridae*). Where composition is intact, ESM3Di is level with its teacher.

**1e. Is the Foldseek scoring model mis-specified for predicted 3Di? DONE 2026-12-01 — null**
([substitution_matrix](../substitution_matrix/README.md)). The 3Di substitution matrix, its background
frequencies and its lambda were all estimated from real structure-derived 3Di, so they are mis-specified for
ESM3Di's output. Re-estimating all three with the same log-odds estimator, using residue correspondences from
the *structure* alignments rather than the predicted ones, gives a visibly different matrix: coil self-score
D–D falls from 4 to 1–3 and the mean diagonal rises from 6.65 to 9.35. The estimator was validated first — run
on structure 3Di it reproduces Foldseek's shipped matrix at Pearson 0.961 and recovers D–D = 4 and lambda
0.354 against the file's 0.352.

**It recovers none of the gap.** Gap-set mean sensitivity goes 0.395 (default) to 0.372 (honest
leave-one-family-out) to 0.384 (pooled, a leaky upper bound fitted on the family it is scored on). No gap-set
protein improves. At matched background rate the change is within noise (+0.8, −0.2, −2.5 pp). The
distribution-mismatch hypothesis is refuted in its testable form: **the gap is missing information, not a
mis-specified scoring model.**

What the refit *is* good for is calibration — false positives fall from 135 to 24 (or 11 pooled) in the
*Rhabdoviridae* and 39 to 3 in the *Flaviviridae* at a cost of 0.013 sensitivity, against masking's 135 to 1
at a cost of 0.060. If calibrated E-values ship, a refitted matrix is the route.

**1d. Single-sequence ColabFold on the gap set. A few GPU-hours. The clean control, and now the decisive item.**
The ProstT5 comparison above cannot separate "single sequences do not carry this fold" from "ProstT5 has seen
almost no viral glycoproteins". Running ColabFold *without* an MSA varies only the MSA — same architecture, same
weights, same training domain as the reference structures themselves.

| If AF2-no-MSA on the gap set... | then |
|---|---|
| fails on E/E1/E2 and M, succeeds on N, G, VP1 | the gap set *is* the MSA-resident set; no single-sequence model fixes it at any size or domain, and retraining is close to settled as not worth it |
| still recovers E2 or M structure | the information is in the single sequence and ESM3Di is failing to extract it — a model-and-training problem, which would make the pLDDT inversion decisive rather than suggestive |

Cost: 626 glycoproteins plus 578 rhabdovirus proteins at ColabFold-no-MSA throughput (0.084 seq/s measured in
[speed](../../../benchmarks/speed/README.md)) is a few GPU-hours. The reference 3Di, the labels and all the
scoring machinery already exist. Run this before the Track 3 probe: a frozen probe tells you what *ESM C's*
representation carries, whereas this tells you what any single sequence carries.

**Probe A. Is capacity the constraint? DONE 2026-12-01 — RESULT RETRACTED, see the control**
([capacity_probe](../capacity_probe/README.md)). The first run trained a head on a frozen backbone and scored
it on the same proteins, reaching 0.977 on the gap set against 0.982 on the guard set, which I read as
exonerating capacity. **A control experiment overturned that.** The identical head reaches 0.884 on labels
shuffled within each protein — i.e. on nothing learnable — so selectivity is only +0.103 and the fitted number
was mostly memorisation.

With a proper held-out split by genus and the control task (Hewitt & Liang 2019), the result reverses:
held-out accuracy is **0.340 on the gap set against 0.484 on the guard set**, over a 0.205 marginal baseline —
so decodability above baseline is roughly **half** for the failing proteins. In the generalisation regime the
backbone's representation carries measurably less structure for exactly the proteins ESM3Di fails on.

Two consequences. (i) The claim "a larger backbone is not indicated" is withdrawn; all three arguments against
scale — ProstT5, single-sequence ColabFold, and this probe — have now failed. (ii) The new result is *weak
positive* evidence for a representation limit, but it cannot distinguish "ESM C 300M is too weak" from "no
single-sequence representation encodes these structures". Both predict it.

**Probe B. Does targeted training generalise to distant homologues? NOT YET RUN — now the open question.**
Fine-tune on gap-set proteins from a subset of genera, evaluate distant-homologue search on held-out genera.
All the data is already on this cluster. This is the only remaining experiment that can justify a training
programme, and it tests learnability rather than capacity.

### Track 2 — applications, the main effort

- **Ship the union workflow.** Make "ESM3Di 3Di search, combined with a sequence profile search" a documented,
  recommended recipe with the measured numbers behind it. This is the strongest supported claim in the project
  and currently appears only in an analysis README.
- **Validate the trees, or restate what they show.** Either benchmark the metagenomic tree workflow against an
  amino-acid or ProstT5 baseline with a quantitative criterion, or write the limitation explicitly. Given the
  *Filoviridae* jackknife result, the honest current claim is "feasible at this scale", not "better".
- **Build one scale benchmark.** Something in the regime where speed is the point: a virome-scale search or
  annotation task with a similarity-independent evaluation, where AF2 cannot be run at all. This is the
  application the speed number actually licenses, and nothing in the record tests it.
- **Tighten the scope statement** in the top-level README to the measured boundary.

### Track 3 — the one training experiment worth running, conditional on Track 1

**Frozen-backbone probe.** Not a bigger model: a *probe*. Freeze the backbone, train only the CNN head, on
(i) stock ESM C 300M, (ii) ESM C 600M, (iii) the viral MLM backbone if 1a/1b make it interesting. Score by
alignment recovery on the gap set, which does not saturate and correlates -0.95 with the gap.

This answers the one question that decides whether any fine-tuning can help: *does the representation encode
these folds at all?* If no frozen representation carries flavivirus E2 or rhabdovirus M structure, no backbone
size will fix it and the matter is settled for a few GPU-hours instead of a training program. If 600M carries
noticeably more than 300M, that is the first real evidence for scale — which nothing currently provides.

Prerequisites that are genuine blockers today: the BFVD split and per-residue pLDDT are not on this cluster, and
ESM C 600M is not downloaded.

## What not to do

- **A full retraining run with a larger backbone.** The only direct scale evidence available points the wrong
  way (ProstT5, ~10x, worse on exactly these proteins), the colleague has already run larger-backbone
  configurations, and the pretraining-coverage motivation came out null. Revisit only if the frozen probe shows
  a 300M-to-600M difference on the gap set.
- **A search-aligned or pairwise training objective.** Alignment recovery is the right thing to *monitor*; that
  does not make it the right thing to optimise. It is a homology-dependent, label-dependent objective, and the
  implementation cost is out of proportion to a target that is partly unreachable anyway.
- **Logit weighting by the training state prior as a headline change.** The tau sweep showed the missing
  information is not in the probabilities. Keep it only as a cheap ablation arm.
- **More Viro3D benchmark families.** Four of six failed the screen.
- **Chasing rhabdovirus P or flavivirus E2.** P defeats structure-derived 3Di too (0.698); E2 is matched by
  jackhmmer at 0.824. Revisit only if Track 1d shows AF2-no-MSA recovers them.
- **Re-running the false-positive analysis or tuning masks.** Closed by
  [composition_bias](../composition_bias/README.md): the count is a calibration artifact and masking trades
  roughly 1:1 at matched background rate.

## Revision to the success bar

[EVALUATION.md](EVALUATION.md) sets the gap-set mean at 0.50 to continue past the pilots and 0.63 to "beat the
profile line". The analysis above says 0.63 is probably not reachable by a single-sequence model, and that
beating profiles is not the right goal given that the union of the two is near structure performance.

Proposed replacement, pending the Track 1 results:

- **Primary target: rhabdovirus M, 0.563 to >= 0.85**, with flavivirus E1 as a secondary (0.454 to >= 0.65).
  These are the two proteins with demonstrated single-sequence headroom.
- **Excluded from the bar: rhabdovirus P and flavivirus E2**, reported but not steered by, on the same logic
  that puts picornavirus 2B and 3A in the control set — structure 3Di or sequence profiles already match or
  beat what a 3Di model could reach.
- **Regression guard unchanged.** Cross-protein false positives at E < 1e-3 are *dropped* rather than added:
  [composition_bias](../composition_bias/README.md) shows the count is a threshold artifact of an inflated
  background, not a property of the model's ranking. In its place, report **distant homologues recovered at
  the 99.9th percentile of the configuration's own non-homologous background** — threshold-free, and the
  released baselines are 40.7% / 75.6% / 73.7% against the structures' 79.9% / 94.7% / 74.6%.

Keeping the gap-set mean as the headline bar would mean judging training runs partly on proteins no
single-sequence model is going to get.

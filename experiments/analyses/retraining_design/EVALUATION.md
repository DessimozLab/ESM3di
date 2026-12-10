# Evaluation suite for the retraining experiments

Fixed before any training run, so that configurations are judged against a bar set in advance rather than one
chosen after seeing results. Every choice below is tied to a measurement made in
[README.md](README.md), [searchability](../searchability/README.md),
[profile_search](../profile_search/README.md) or the benchmark folders.

## What the suite has to decide

1. Which Tier 1 / Tier 2 pilot configuration, if any, is worth a full training run.
2. Whether the full run, once done, improves on the released model enough to change what we claim.
3. Whether anything regressed.

It must also be runnable on an arbitrary checkpoint, because two existing checkpoints
(`esm3di_from_mlm/epoch_5.pt`, `esm3di_from_mlm_fixed/epoch_5.pt`) need re-evaluating the moment they can be
copied across (README section 1).

## Tier A — decision metrics

**Per-protein sensitivity up to the first false positive**, on the three distant-homologue benchmarks
(*Flaviviridae* E/E1/E2, 613 proteins; *Rhabdoviridae* N/P/M/G, 578; *Picornaviridae* VP1/2B/2C/3A/3C/3D, 353),
each reported next to two reference lines: structure-derived 3Di and jackhmmer.

*Why per protein.* The aggregate hides the effect entirely. The *Rhabdoviridae* aggregate AUC is 0.951, which
looks healthy, while N and G sit at 0.995 and 0.984 (level with structures) and M and P at 0.563 and 0.101.
A configuration that lifts the aggregate by improving N would pass an aggregate test and be worthless.

*Why sensitivity rather than AUC.* Both were computed throughout; sensitivity discriminates far better at the
protein level. For rhabdovirus M, AUC is 0.949 against the structure's 0.991 — a 0.04 difference — while
sensitivity is 0.563 against 0.985. AUC is kept as a secondary column, not as the bar.

*Why structure 3Di as a reference line.* Absolute sensitivity conflates "the model is bad" with "the protein is
hard". Picornavirus 2B and 3A sit at 0.281 and 0.232, but structure 3Di only reaches 0.289 and 0.280 on them —
nothing is being lost there. The quantity to move is the **gap** (structure minus candidate).

*Why jackhmmer and not MMseqs2 as the sequence line.* Pairwise MMseqs2 is a strawman. jackhmmer reaches 0.923
on the *Flaviviridae* against ESM3Di's 0.875, and 0.929 against 0.951 on the *Rhabdoviridae*
([profile_search](../profile_search/README.md)). Any claim about beating sequence methods has to clear the
profile line. Pairwise MMseqs2 stays only as a floor.

**SCOPe viral subset**, family and superfamily sensitivity, as a regression guard only. ESM3Di is already at
0.909 / 0.392 against the structures' 0.926 / 0.398, so there is little headroom; its job is to catch a
configuration that wins on viral surface proteins by breaking general structural search.

### Decision set and control set

| Set | Proteins | Role |
|---|---|---|
| **Gap set** | flavi E, E1, E2; rhabdo M, P | what must improve |
| **Guard set** | rhabdo N, G; picorna VP1, 2C, 3C, 3D; SCOPe | must not regress |
| **Control set** | picorna 2B, 3A | structure 3Di also fails here; large gains are a warning sign, not a success |

## Tier B — tracking metric, used during and between pilots

**Alignment recovery**, per protein, on a frozen pair set: the share of residue correspondences in the
structure-3Di alignment of two homologues that the predicted-3Di alignment reproduces
([searchability](../searchability/README.md)).

*Why.* It correlates -0.95 with the gap across 13 protein classes, against -0.45 for per-residue identity. It
does not saturate: picornavirus 2C, 3C, 3D and VP1 all sit at sensitivity exactly 1.000 while their recovery
spans 0.611 to 0.893, so it still ranks configurations where the decision metric has hit its ceiling. It costs
one Foldseek run on the predicted 3Di.

*Why it is not the decision metric.* Recovery and sensitivity both derive from Foldseek alignments of the same
predicted 3Di, so it is a high-resolution proxy for the outcome rather than an independent check on it.

*How it is used.* Rank many pilot configurations on recovery; run Tier A only on the finalists. This also limits
how much selection pressure is applied to the decision metric.

## Tier C — diagnostics, reported but never steered by

| Diagnostic | Why it is kept |
|---|---|
| Per-residue identity to structure 3Di (incl. MetaVR) | The historical headline number; must still be reported for comparability, but it inverts in 3 of 13 classes (rhabdo P: highest identity in its family, largest gap; picorna 3A: highest identity overall, unsearchable; rhabdo N: low identity, perfect search) |
| Coil over-prediction ratio on residues with reference pLDDT >= 70 | The failure signature: 1.0-1.6x in Picornaviridae against 2.3-3.2x in Flaviviridae, where ESM3Di calls 42-47% of confidently folded residues coil. Shows whether a change fixed the mechanism or merely moved a score |
| Rank of the true state, and top-3 accuracy, on the same residues | Separates "representation lacks it" from "decision rule is skewed". Currently the true state is outside the top three in 60-70% of coil-collapsed residues, with p(true) ~0.08 against p(coil) ~0.31 |
| Homologue consistency, coil-corrected, split into correct / same-error / inconsistent | Explains recovery. A same-error of 0.224 is why rhabdovirus N searches perfectly at 0.358 identity |

**Not included and why:** substitution-weighted identity moved the correlation with the gap only from -0.45 to
-0.51, so it is not a repaired version of identity and adds nothing. Raw homologue consistency is excluded as a
headline because it is gameable — flavivirus E2 is *more* consistent than its own structures (0.503 against
0.469) while failing worst, since 58% of that consistency is both homologues collapsing to coil.

## Success bar, fixed now

Mean sensitivity over the five gap-set proteins:

| | Mean sensitivity on the gap set |
|---|---|
| Released ESM3Di | **0.394** |
| jackhmmer | 0.626 |
| Structure-derived 3Di | 0.840 |

- **Minimum worth continuing past the pilots:** 0.50, i.e. roughly a quarter of the gap to structures closed.
  Below this, a full run is not justified.
- **Bar that changes the application argument:** 0.63, i.e. beating the profile-search line on the proteins
  where profiles currently win. This is the number that matters for claiming ESM3Di beats sequence methods.
- **Regression guard:** no guard-set protein currently at or above 0.95 may fall below 0.95; SCOPe family and
  superfamily within 0.01 of their re-established baselines.
- **Warning condition:** a large gain on the control set (picorna 2B, 3A) without a corresponding gain on the
  gap set suggests a degenerate solution rather than better structure prediction.

Comparisons against the released model use a paired bootstrap over sequences, as in the existing benchmarks.

## Frozen evaluation sets and sampling discipline

The three family benchmarks are already fixed (613 / 578 / 353 proteins, selections checksummed and
reproducible from `prepare_viro3d.py`).

Both derived subsets were checked after a `shuf --random-source=<(yes)` draw was found to be degenerate
elsewhere (README section 3, where two deciles of a database received zero entries):

- **SCOPe 4,000-domain subset: validated and kept.** Its positions in the 15,966-domain source are uniform
  (decile counts 375-424 against an expected 400), so the 0.909 / 0.392 baselines stand as bars.
- **MetaVR 3,000-protein subset: cannot be validated here**, since the 10,000-protein source lives on the
  machine that holds the training data and is not mounted on this cluster. Acceptable only because MetaVR
  identity is a Tier C diagnostic, not a bar. If it is ever promoted, the subset must be redrawn first.

All future sampling uses a seeded RNG with a reported decile check.

The v3-novel out-of-distribution set (16,394 entries) is included and labelled for what it is: generalisation to
**short phage proteins** (median 92 residues, 76% Duplodnaviria), not to the protein classes the benchmarks
cover.

## Known blind spots, accepted rather than fixed

Everything except SCOPe is eukaryotic-virus structural proteins from three families. There is no phage benchmark
and no non-structural-protein benchmark with similarity-independent labels. Building one was attempted: of four
Viro3D families screened, two failed the go/no-go check because their genera are not divergent enough
([phylogeny/viro3d](../phylogeny/viro3d/README.md)). Rather than spend more on benchmark construction, this is
recorded as a scope limit on any claim the suite supports.

## Harness validation (2026-11-25)

[evaluate_checkpoint.py](evaluate_checkpoint.py) was validated by running it on the released model and checking
that it reproduces the per-protein sensitivities already published by the benchmark notebooks: exact for 10 of
13 protein classes, and within 0.001 for the three *Flaviviridae* (float16 storage of the probabilities flips a
handful of near-tie residues). Baseline in [results/released/](results/released/); gap-set mean 0.3947, guard-set
minimum 0.9839, control-set mean 0.2568.

Two bugs were found by that check and are worth recording, because both would have biased pilot comparisons:

- **Pair direction.** The harness first scored each pair with the better of the two search directions, while the
  benchmarks take the hit of the alphabetically first sequence against the second and fall back to the reverse.
  Best-of-both is never worse, so every sensitivity came out high — mean +0.0071, and *all thirteen* differences
  positive. Since the structure-3Di and jackhmmer reference lines are read from the published tables, the
  candidate was being scored by a more generous rule than the lines it is compared against. Any convention is
  defensible; mixing two is not.
- **Coil ratio.** Averaging per-protein coil ratios divides by zero for proteins with no coil among their
  confident residues, giving picornavirus 2B and 3A ratios of 9,079,276 and 1,357,324. The ratio is now pooled
  over the protein class (2B 1.16, 3A 1.02).

## Operational requirements

- One script taking a checkpoint path and emitting the Tier A/B/C tables, so the same code evaluates the
  released model, the two MLM checkpoints, every pilot and the final run.
- Inference is the only GPU step: about one minute for the 1,544 benchmark proteins. Everything else is CPU.
- Record checkpoint and code hashes with every run, as
  `benchmarks/quality/3di_alignment_mlm_vs_3di_only.ipynb` does.
- **Use `/users/fweikert/miniforge3/envs/esm3di`** (home directory, durable): numpy 1.26.4, pandas 3.0.6,
  torch 2.14.1+cu130, transformers 4.57.6, peft 0.21.2, Bio, matplotlib, nbformat, esm3di 0.2.0. It lacks scipy
  and sklearn, which nothing in the suite needs.
- **Do not use `/scratch/fweikert/envs/esm3di-test`.** It is unrecoverable: `numpy`, `sklearn` and `matplotlib`
  lost their `__init__.py`, and its *standard library* is damaged too (`json` fails to import). torch was
  importable there on 2026-11-18 and gone by 2026-11-25, so it degraded during use. Historical notebooks that
  reference it (`phylogeny/flaviviridae/*.ipynb`, `benchmarks/quality/scope_family.ipynb`,
  `3di_alignment.ipynb`, `polyprotein_cut/*.ipynb`) retain valid stored outputs but cannot be re-executed
  against it.

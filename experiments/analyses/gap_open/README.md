# Should `--gap-open 12` become the default?

**Verdict: yes for documented search, no as the `esm3di foldtree` default.** The two halves of that sentence
rest on different measurements, and the split is the result: raising the gap-open penalty from Foldseek's
default of 10 to 12 improves every *search* metric for predicted 3Di, while the fold-tree pipeline — the one
place the package actually invokes Foldseek — cannot receive that benefit and has its trees measurably
rewritten in exchange for nothing the available metrics can score as an improvement.

[substitution_matrix](../substitution_matrix/README.md) proposed the change on search evidence alone
([FINDINGS 5](../FINDINGS.md)). This analysis adds the three things that decision needed: the
**structure-derived 3Di control** on the family benchmarks, a **fourth family**, and the **fold trees**, which
no previous sweep scored.

---

## What a gap-open change actually touches

`esm3di foldtree` is the package's only Foldseek call. It runs

```
foldseek easy-search db db allvall_1.csv tmp --exhaustive-search --alignment-type 2 -e inf \
    --format-output 'query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits'
```

([database_ops.smk](../../../src/esm3di/workflow/rules/database_ops.smk), and the same rule in
[prostt5_db.smk](../../../src/esm3di/workflow/rules/prostt5_db.smk)), then turns `1 - fident` into a distance
([foldseekres2distmat_simple.py](../../../src/esm3di/workflow/scripts/foldseekres2distmat_simple.py)).

Two consequences decide how to read everything below.

1. **No E-value threshold is ever applied.** `evalue` is parsed into a column and never read. So the
   E-value miscalibration that motivates the change — ESM3Di's inflated non-homologous background
   ([composition_bias](../composition_bias/README.md)) — is invisible to the pipeline. Gap-open reaches the
   trees only through the alignments, via `fident`.
2. **The workflow has no structure input path.** Both rules build the database from *predicted* 3Di
   (ESM3Di or ProstT5) out of sequence; `foldseek2tree.structblob2tree` exists in the module but is not wired
   to any rule. So the structure-3Di arm below is a scientific control, **not** a regression in the shipped
   package.

## Design

| | |
|---|---|
| gap-open grid | 10, 11, 12, 13, 14, 16 (families and trees); 10, 12, 14, 16 (SCOPe) |
| families | *Flaviviridae* (613), *Rhabdoviridae* (578), *Picornaviridae* (353), *Orthoherpesviridae* (385) |
| 3Di sources | ESM3Di, structure-derived (AlphaFold2 / ColabFold), ProstT5 |
| search | `--exhaustive-search --alignment-type 2 -e inf`, i.e. the workflow's own settings |
| trees | *Flaviviridae* E, E1, E2 and the combined E/E1/E2 tree, rebuilt as `esm3di foldtree` builds them |
| general guard | SCOPe40 viral set, globally unique hierarchy labels; 4,000-domain subset reported, full 15,966-domain run queued |

Every method is rebuilt from (amino acids, 3Di string) pairs onto one shared identifier set per family, so the
arms are scored over identical queries. Scripts: [common.py](common.py), [family_sweep.py](family_sweep.py),
[tree_sweep.py](tree_sweep.py), [scope_sweep.py](scope_sweep.py), [figures.py](figures.py); run by
[run_all.sbatch](run_all.sbatch) and [run_light.sbatch](run_light.sbatch).

**Harness validation.** Scored with the published convention the harness reproduces the existing numbers
exactly: *Flaviviridae* ESM3Di 0.4616 sensitivity and 39 cross-protein hits at gap-open 10 against FINDINGS 5's
0.4616 / 39, and 0.4614 / 11 at gap-open 12 against 0.4614 / 11; *Rhabdoviridae* 135 → 46;
*Orthoherpesviridae* sensitivity 0.914 / 0.909 / 0.922 and 67 / 7 / 0 cross-protein hits for ESM3Di / ProstT5 /
ColabFold, against FINDINGS 1's 0.914 / 0.909 / 0.922 and 67 / 7 / 0. On SCOPe the independently rebuilt
4,000-domain subset gives ESM3Di 0.9201 / 0.4800 / 0.0043 at gap-open 10, against the corrected published
0.9201 / 0.4801 / 0.0043 ([FINDINGS 10 and 11](../FINDINGS.md)).

**Two pair conventions are reported.** The published family harness scores a pair by its forward search
direction, falling back to the reverse only when the forward hit is absent. A symmetric convention — a pair
counts as found if *either* direction finds it — is the defensible choice and is the primary metric here.
Absolute values differ (*Flaviviridae* ESM3Di 0.4744 symmetric against 0.4616 published); every contrast is
unaffected, because the convention is identical across arms.

---

## 1. Search: gap-open 12 is a clear win for predicted 3Di

ESM3Di, gap-open 10 → 12, symmetric convention
([results/family_sweep.csv](results/family_sweep.csv)):

| family | sensitivity to 1st FP | distant AUC | distant AP | cross-protein hits E<1e-3 | recovery above own background p99.9 |
|---|---|---|---|---|---|
| *Flaviviridae* | 0.4744 → 0.4752 | 0.8875 → **0.8909** | 0.8247 → **0.8302** | 57 → **15** | 40.7 → **41.7 %** |
| *Rhabdoviridae* | 0.7417 → 0.7404 | 0.9540 → 0.9541 | 0.9360 → **0.9374** | 238 → **77** | 75.6 → 75.8 % |
| *Picornaviridae* | 0.7671 → 0.7638 | 0.9367 → **0.9398** | 0.8981 → **0.9036** | 0 → 0 | 73.7 → **74.4 %** |
| *Orthoherpesviridae* | 0.9142 → 0.9148 | 0.9547 → **0.9583** | 0.9334 → **0.9386** | 157 → **3** | 89.1 → **89.5 %** |

Sensitivity to the first false positive is flat (worst case −0.0033), AUC and average precision rise in all
four families, spurious
cross-protein hits fall by 3× to 50×, and the threshold-free measure — distant homologues recovered above the
99.9th percentile of each configuration's *own* non-homologous background, the guard
[DECISION.md](../retraining_design/DECISION.md) proposes — improves in all four. Gap-set mean sensitivity rises
slightly, 0.4078 → 0.4087.

### Why both AUC and average precision

ROC-AUC normalises false positives by the negative count, so it discounts exactly the failure this analysis is
about: a penalty change whose main effect is removing spurious cross-protein hits moves the ROC curve less than
it moves precision. Average precision is therefore reported alongside it, and it is the metric the mechanism
predicts should move more.

It does. Across the ten family × method arms the mean 10 → 12 gain in AP is **2.0×** the mean gain in ROC-AUC
(+0.0031 against +0.0015; the ratio of means is quoted because one arm's AUC gain is ~0, which makes the mean of
per-arm ratios meaningless), and AP improves in **9 of 10** arms against 8 of 10 for ROC-AUC (the extra arm is *Flaviviridae* ProstT5, where
ROC-AUC is flat at −0.0001 but AP gains +0.0027). No arm has the two metrics disagree in a way that would change
the verdict.

The class imbalance here is milder than a database search, which is worth stating rather than assuming: these
benchmarks score same-protein pairs against cross-protein pairs *within one family*, giving positive rates of
25.8 % (*Flaviviridae*), 24.6 % (*Rhabdoviridae*), 15.7 % (*Picornaviridae*) and 10.7 %
(*Orthoherpesviridae*) — roughly 1:3 to 1:9, not the 1:10⁴ at which ROC-AUC becomes actively misleading. Both
metrics are also computed on identical pair sets across the two arms of every comparison, so prevalence cannot
drive the paired difference. The genuinely imbalanced benchmark in this analysis is SCOPe (section 3), and it is
not scored with AUC at all: sensitivity up to the first false positive is a precision-side measure by
construction.

Per protein, nothing in the gap set is harmed: flavivirus E2 +0.0040, rhabdovirus P +0.0011, rhabdovirus M
+0.0005, flavivirus E1 +0.0003, flavivirus E −0.0013. The only loss worth naming is picornavirus 3A
(0.2411 → 0.2229), which structure-derived 3Di loses too (0.2919 → 0.2704).

![search metrics against gap-open](figures/gap_open_family.png)

### The control says the benefit is specific, not general

Structure-derived 3Di, same sweep:

| family | sensitivity 10 → 12 | change |
|---|---|---|
| *Flaviviridae* | 0.8488 → 0.8369 | **−0.0119** |
| *Rhabdoviridae* | 0.9496 → 0.9459 | −0.0037 |
| *Picornaviridae* | 0.7784 → 0.7761 | −0.0023 |
| *Orthoherpesviridae* | 0.9229 → 0.9240 | +0.0011 |

Real 3Di loses an order of magnitude more sensitivity in the *Flaviviridae* than ESM3Di does, and loses
something in three families of four. ProstT5 also loses (*Flaviviridae* 0.3550 → 0.3510,
*Orthoherpesviridae* 0.9109 → 0.9096) while gaining AUC, average precision and calibration.

That pattern is what the mechanism predicts. Raising the gap cost truncates over-extended alignments; it helps
exactly in proportion to how over-extended a method's alignments were. The median alignment length between
unrelated proteins, relative to distant homologues, is 0.50 for ESM3Di in the *Flaviviridae* against 0.28 for
structures — and falls to 0.43 against 0.25 at gap-open 12. Where there is no inflation to remove, the penalty
is a pure cost.

![alignment statistics against gap-open](figures/gap_open_alignment.png)

---

## 2. Trees: gap-open 12 rewrites the topology for no measured gain

The *Flaviviridae* glycoprotein fold trees, rebuilt at each gap-open and scored as
`flaviviridae_trees.ipynb` scores them ([results/tree_sweep.csv](results/tree_sweep.csv)):

| | ESM3Di | structure 3Di | ProstT5 |
|---|---|---|---|
| Robinson-Foulds distance to the gap-open 10 tree, per protein | 0.12 – 0.23 | 0.09 – 0.22 | 0.16 – 0.24 |
| Robinson-Foulds distance, combined E/E1/E2 tree | **0.279** | **0.667** | **0.369** |
| monophyly fraction, combined | 0.920 → 0.915 | 0.801 → 0.717 | 0.879 → 0.811 |
| root-to-tip CV, E | 0.119 → 0.127 | 0.145 → **0.309** | 0.093 → 0.111 |
| root-to-tip CV, combined | 0.124 → 0.135 | 0.383 → 0.482 | 0.163 → 0.167 |
| mean pairwise distance, combined | 2.51 → 2.58 | 3.01 → **3.57** | 2.49 → 2.53 |

Roughly a quarter of the bipartitions of a per-protein tree change between gap-open 10 and 12, and two thirds
of the combined structure tree's. Root-to-tip CV — the clock-likeness metric of the published ultrametricity
figure — degrades almost everywhere, severely for structure-derived 3Di. Monophyly is a wash at best. The
distance scale inflates, because `fident` on distant pairs *falls* as the penalty rises — mean `fident`
across gap-open 10 / 12 / 16 goes 0.1455 → 0.1419 → 0.1389 for ESM3Di in the *Flaviviridae*, and falls in
three of the four families (flat in the *Orthoherpesviridae*). The shorter alignment Foldseek chooses at a
higher gap cost is not a better-matching core: it is a different and less identical path. Means are quoted
rather than medians because Foldseek writes `fident` to three decimals, which is too coarse a grid for a
median to resolve a change this size.

![tree metrics against gap-open](figures/gap_open_trees.png)

### How far can the resampling be pushed? Not far

A paired delete-20 % resampling was run, 100 replicates, identical subsets for both arms
([results/tree_jackknife.csv](results/tree_jackknife.csv),
[results/tree_resampling_summary.csv](results/tree_resampling_summary.csv)) — but **no significance test is
computed from it, and none should be.** Each replicate keeps 80 % of the sequences, so any two replicates
share about two thirds of their tips. The replicates are not independent draws, the effective sample size is
far below 100, and both a percentile interval and a sign test over them would claim a confidence the design
cannot support.

What the replicates can show is whether a direction is *consistent* under taxon sampling. Read only that way:

| 3Di source | dataset | mean monophyly difference | favouring 12 | favouring 10 | ties | replicates more clock-like at 12 |
|---|---|---|---|---|---|---|
| ESM3Di | E | −0.0004 | 40 | 44 | 16 | 17 |
| ESM3Di | E1 | +0.0059 | 55 | 26 | 19 | 27 |
| ESM3Di | E2 | +0.0047 | 52 | 17 | 31 | 47 |
| ESM3Di | E/E1/E2 | −0.0039 | 32 | 60 | 8 | 16 |
| ProstT5 | E | +0.0031 | 53 | 26 | 21 | 18 |
| ProstT5 | E1 | −0.0038 | 20 | 42 | 38 | 33 |
| ProstT5 | E2 | −0.0020 | 34 | 40 | 26 | 1 |
| ProstT5 | E/E1/E2 | −0.0273 | 5 | 92 | 3 | 15 |
| structure 3Di | E | −0.0218 | 5 | 88 | 7 | 5 |
| structure 3Di | E1 | +0.0068 | 42 | 25 | 33 | 29 |
| structure 3Di | E2 | −0.0077 | 23 | 51 | 26 | 11 |
| structure 3Di | E/E1/E2 | −0.0716 | 3 | 97 | 0 | 6 |

Monophyly goes in both directions and the magnitudes are small against a metric that sits at 0.93–0.98 for E1
and E2 — [FINDINGS 16](../FINDINGS.md) already notes that this limits what monophyly can discriminate, and the
*Filoviridae* jackknife likewise separated nothing. **Monophyly does not decide this question, and should not
be used to.** The only direction that is consistent across arms is root-to-tip CV: fewer than half the
replicates are more clock-like at gap-open 12 in 11 of 12 arms.

### What the tree arm does and does not establish

**Establishes, without any resampling or test:** the trees change. Robinson-Foulds distance to the gap-open 10
tree is a direct measurement of the built trees — 0.12–0.23 per protein for ESM3Di, 0.279 for its combined
tree, 0.667 for the combined structure tree. Mean pairwise distance inflates in 12 of 12 arms. These are
measurements, not inferences.

**Does not establish:** that the resulting trees are *worse*. Monophyly is mixed and near ceiling; root-to-tip
CV degrades consistently but is one descriptive statistic on one family's glycoproteins.

So the tree arm supports a conservatism argument, not a harm argument: raising the penalty measurably
rewrites the trees and has no demonstrated benefit in them.

---

## 3. General regression guard: SCOPe40 viral

The viral-family benchmarks are four clades. Before changing a documented default, the general
structural-recognition benchmark has to agree. Sensitivity up to the first false positive at family,
superfamily and fold level, **4,000-domain subset**, globally unique hierarchy labels, each method searched against its
own database ([results/scope_sweep_subset.csv](results/scope_sweep_subset.csv)):

| 3Di source | gap-open | family | superfamily | fold |
|---|---|---|---|---|
| ESM3Di | **10** | 0.9201 | **0.4800** | 0.0043 |
| ESM3Di | **12** | 0.9202 | **0.4785** | 0.0043 |
| ESM3Di | 14 | 0.9198 | 0.4775 | 0.0042 |
| ESM3Di | 16 | 0.9195 | 0.4762 | 0.0037 |
| ProstT5 | **10** | 0.9131 | **0.4651** | 0.0031 |
| ProstT5 | **12** | 0.9132 | **0.4617** | 0.0033 |
| ProstT5 | 14 | 0.9123 | 0.4587 | 0.0034 |
| ProstT5 | 16 | 0.9111 | 0.4581 | 0.0028 |
| structure 3Di | **10** | 0.9357 | **0.4841** | 0.0114 |
| structure 3Di | **12** | 0.9355 | **0.4808** | 0.0104 |
| structure 3Di | 14 | 0.9344 | 0.4782 | 0.0099 |
| structure 3Di | 16 | 0.9331 | 0.4757 | 0.0097 |

Change from gap-open 10 to 12:

| 3Di source | family | superfamily | fold |
|---|---|---|---|
| ESM3Di | +0.0001 | -0.0015 | +0.0001 |
| ProstT5 | +0.0000 | -0.0034 | +0.0002 |
| structure 3Di | -0.0002 | -0.0033 | -0.0010 |

**Nothing gains anywhere that matters.** All three 3Di sources lose superfamily sensitivity, monotonically
across the whole grid. Family sensitivity is flat to four decimals, and fold sensitivity moves by +0.0001
and +0.0002 for ESM3Di and ProstT5 — inside the noise of a statistic whose absolute value is 0.003-0.004 —
while falling 0.0010 for structures, a 9 % relative loss. ESM3Di loses the least — about half what the
other two lose — which is the family-benchmark mechanism seen from the other side: the method carrying the
most alignment over-extension pays the smallest net penalty when that over-extension is trimmed. But "loses
least" is not "gains", and on this benchmark there is no spurious-hit problem for the penalty to fix.

This is the result that bounds the search recommendation. `--gap-open 12` is **a correction for a specific
calibration pathology — ESM3Di's inflated non-homologous background on viral protein families — not a better
setting in general.** Recommend it for distant-homologue search on predicted 3Di, where the
pathology is what limits precision; do not recommend it as a blanket Foldseek setting.

![SCOPe sensitivity against gap-open](figures/gap_open_scope.png)

**Read the method ranking with care at this scale.** ESM3Di's superfamily sensitivity here (0.4800) sits only
0.004 behind structure-derived 3Di (0.4841), where the full 15,966-domain set puts that gap at −0.032
([FINDINGS 10](../FINDINGS.md)) — eight times larger. Sensitivity up to the first false positive is not
scale-invariant ([FINDINGS 11](../FINDINGS.md)): a larger database gives more chances of an early false
positive and penalises the weaker method more. **The subset understates how far ESM3Di sits behind
structures, and these numbers should not be quoted as a method comparison.** The gap-open contrast is
unaffected, because it is measured within one scale. The full-set run is queued
([run_all.sbatch](run_all.sbatch) stage 3) and will replace this section when it completes.

---

## Verdict

**Adopt `--gap-open 12` as the documented setting for distant-homologue *search* on predicted 3Di.** This is
the well-measured half: four families, three 3Di sources, a harness that reproduces every published number.
It is free in sensitivity (worst case −0.0033), better in AUC and average precision in all four families, better in
background-calibrated recovery in all four, and it removes 74 % to 98 % of the spurious cross-protein hits
wherever there are any. Nothing in the gap set is harmed.

Scope that recommendation to what section 3 supports: it is a **fix for a calibration pathology, not a
better setting in general.** On SCOPe nothing gains and every method loses a little superfamily sensitivity
(ESM3Di −0.0015, the others about −0.0033). Recommend it where the inflated non-homologous background is
what limits precision — distant-homologue search on predicted 3Di — and not as a blanket Foldseek setting.

**Do not change the `esm3di foldtree` default.** Note the asymmetry in how strong these two statements are.
The first rests on a benefit measured four ways; the second rests on the *absence* of a benefit plus a
measured cost in churn:

* the pipeline applies no E-value threshold, so it cannot receive the calibration benefit at all — that is
  structural, not statistical;
* the change nevertheless rewrites roughly a quarter of the bipartitions of a per-protein tree and two
  thirds of the combined structure tree, which is a direct measurement;
* and the tree metrics available cannot show that the rewritten trees are better or worse. Monophyly sits
  near its ceiling and moves in both directions; root-to-tip CV degrades consistently but is a single
  descriptive statistic on one family.

Changing a default that moves published figures, on a pipeline that cannot benefit, with no metric able to
show the result is an improvement, is not a trade worth making. If better tree-quality metrics arrive later,
this is worth revisiting — the question would then be open again rather than settled against.

**If the setting is exposed, expose it as a flag, not a default.** A `gap_open` key in
[config.yaml](../../../src/esm3di/workflow/config.yaml) threaded into the two `foldseek_allvall` rules, with
the recommendation attached to search rather than to tree building.

### What this changes in the record

[FINDINGS 5](../FINDINGS.md) reads "the practical fix is `--gap-open 12`" and rates it **high confidence
within the tested benchmarks**. That remains true as written — the tested benchmarks were search benchmarks.
What it did not test, and what this analysis adds, is that the control loses more than ESM3Di gains and that
the pipeline that would inherit the default is the one place the change does not pay. The entry should be
narrowed to search.

### Limitations

* The tree arm is *Flaviviridae* glycoproteins only. The *Filoviridae* trees were not rebuilt.
* Trees are built on the 613 classified sequences, which is the jackknife's construction, not the
  626-sequence published tree that includes the unclassified tips. Absolute monophyly therefore differs from
  [FINDINGS 16](../FINDINGS.md); every contrast here is paired on identical tip sets.
* The *Rhabdoviridae* and *Picornaviridae* ProstT5 3Di databases were removed by a scratch cleanup and could
  not be rebuilt (no GPU on the allocated node), so those two families have no ProstT5 arm. SCOPe carries
  ProstT5 at every gap-open instead.
* Gap-extend was left at Foldseek's default of 1 throughout. Only gap-open was swept.
* **No significance test is attached to any tree result.** The delete-20 % replicates overlap by about two
  thirds of their tips, so they do not support one, and the tree metrics themselves (monophyly near
  ceiling, one family) have limited power to separate methods — the same limitation
  [FINDINGS 16](../FINDINGS.md) records for the *Flaviviridae* and *Filoviridae* comparisons. The tree arm
  is used here only for what it measures directly: that the topology and the distance scale change.

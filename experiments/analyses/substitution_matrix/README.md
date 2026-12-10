# Is the Foldseek substitution matrix mis-specified for predicted 3Di?

**Question.** Foldseek's 3Di substitution matrix, its background frequencies and its lambda were all estimated
from *real* structure-derived 3Di. ESM3Di's output has a different state distribution
([composition_bias](../composition_bias/README.md)), so the whole scoring model is mis-specified for it. Does
that mismatch cost real sensitivity — i.e. is part of the distant-homologue gap a toolchain artifact rather
than a model deficit? If so, that would be the strongest argument for a training objective that matches the
output distribution.

**Method.** [fit_matrix.py](fit_matrix.py) re-estimates the matrix with the same BLOSUM-style log-odds
estimator Foldseek used, but applied to ESM3Di's own output. Residue correspondences come from the
**structure** 3Di alignments, never from the predicted ones, which would be circular. Each protein class is
normalised to contribute equally; lambda is solved so that `sum p(a)p(b)exp(lambda*s(a,b)) = 1`, and the
background and lambda are written into the matrix file so that E-values are recomputed consistently.
[evaluate_matrix.py](evaluate_matrix.py) re-searches with `--sub-mat` and scores with the benchmark's own
convention. Intermediates in `/scratch/fweikert/submat` (not tracked).

**Two validations passed before the result was read.** The estimator applied to *structure* 3Di reproduces
Foldseek's shipped `mat3di.out` at **Pearson 0.961**, recovering D–D = 4 exactly and lambda 0.354 against the
file's 0.352. And passing the stock matrix explicitly through `--sub-mat` reproduces the default search exactly
in all three families.

## Results (2026-12-01)

Fitted matrices ([results/matrix_fits.csv](results/matrix_fits.csv), [matrices/](matrices)): the ESM3Di refits
differ substantially from Foldseek's (Pearson 0.76–0.84), with coil self-score **D–D falling from 4 to 1–3**
and the mean unweighted diagonal rising from 8.20 to 9.35. The mismatch is real.

**But the raised diagonal is mostly a background artifact, not a consistency gain**
([state_consistency.py](state_consistency.py), [results/state_consistency.txt](results/state_consistency.txt)).
Measured directly as `P(partner state = a | query state = a)` at structural correspondences — a quantity with no
background in it — ESM3Di and the structures are level: frequency-weighted **0.608 against 0.617**. ESM3Di's
states are *not* more reproducible between homologues. What has changed is concentration: **60.5% of ESM3Di
residues are D or V against 42% of reference residues**, so the rarer states have much smaller `p(a)^2`
denominators and their log-odds self-scores inflate mechanically. Every state that became rarer gained
self-score (A, F, H, N, R each +3 or +4) and the two that became commoner lost it (D 4 to 2, V 3 to 2).

There is real fine structure underneath, in both directions: the two rarest states become markedly *more*
reproducible (E 0.722 to 0.893, Y 0.658 to 0.847) while several mid-frequency ones become clearly *less*
(K 0.786 to 0.605, I 0.582 to 0.413, W 0.603 to 0.436, P 0.508 to 0.395). It describes the failure mode; it
does not suggest an intervention, since the intervention was tested below and is null.

Leave-one-family-out is the honest number; pooled is a leaky upper bound (fitted on the family it is scored on).

| | distant AUC | sensitivity to 1st FP | other-protein pairs E<1e-3 | recovered at matched background |
|---|---|---|---|---|
| *Flaviviridae* default | 0.875 | 0.462 | 39 | 40.7% |
| *Flaviviridae* refit, leave-one-out | 0.865 | 0.437 | **3** | 41.5% |
| *Flaviviridae* refit, pooled | 0.867 | 0.437 | 4 | 41.7% |
| *Rhabdoviridae* default | 0.951 | 0.735 | 135 | 75.6% |
| *Rhabdoviridae* refit, leave-one-out | 0.944 | 0.722 | **24** | 75.4% |
| *Rhabdoviridae* refit, pooled | 0.953 | 0.740 | **11** | 77.6% |
| *Picornaviridae* default | 0.927 | 0.764 | 0 | 73.7% |
| *Picornaviridae* refit, leave-one-out | 0.888 | 0.746 | 0 | 71.2% |
| *Picornaviridae* refit, pooled | 0.927 | 0.759 | 0 | 73.6% |

Gap-set mean sensitivity (flavi E/E1/E2, rhabdo M/P): **0.395 default, 0.372 leave-one-out, 0.384 pooled**.
No gap-set protein improves; flavivirus E1 falls the most (−0.064 / −0.057).

## Gap-penalty sweep: closing the loophole (2026-12-01)

The refitted matrix has a different scale from Foldseek's, so the default penalties (`gap-open 10`,
`gap-extend 1`) are relatively cheaper against it and the comparison above is not strictly like-for-like.
[gap_penalty_sweep.py](gap_penalty_sweep.py) sweeps `gap-open` over 10/12/14/16 for **both** matrices — the
stock arm being the control that separates a penalty effect from a matrix effect
([results/gap_penalty_sweep.csv](results/gap_penalty_sweep.csv)).

| gap-open | stock, sens | stock, FP | refit, sens | refit, FP |
|---|---|---|---|---|
| *Flaviviridae* 10 | 0.462 | 39 | 0.437 | 3 |
| *Flaviviridae* 12 | 0.461 | 11 | 0.430 | 1 |
| *Flaviviridae* 14 | 0.460 | 3 | 0.418 | 0 |
| *Flaviviridae* 16 | 0.454 | 0 | 0.407 | 0 |
| *Rhabdoviridae* 10 | 0.735 | 135 | 0.722 | 24 |
| *Rhabdoviridae* 12 | 0.735 | 46 | 0.713 | 14 |
| *Rhabdoviridae* 14 | 0.731 | 16 | 0.703 | 5 |
| *Rhabdoviridae* 16 | 0.725 | 6 | 0.693 | 2 |

**The null is robust.** For the refitted matrix, sensitivity falls *monotonically* as gap-open rises, in all
three families — the default 10 was already its best setting, and there is no hidden gain from rescaling the
penalties to the new matrix. The refit does not beat the stock matrix at any penalty tried.

**But the sweep found a better practical fix than the refit.** On the **stock** matrix, raising `gap-open` from
10 to 12 cuts false positives from 135 to 46 in the *Rhabdoviridae* and 39 to 11 in the *Flaviviridae*, with
sensitivity changing by −0.000 and −0.001. At gap-open 14 it is 16 and 3 false positives for −0.004 and −0.002.
That is one flag, no new matrix, and a far better trade than either the refit (135 to 24 at −0.013) or
low-complexity masking (135 to 1 at −0.060).

It also **independently confirms the mechanism** of [composition_bias](../composition_bias/README.md): the
spurious hits are long, gap-containing alignments extended through low-complexity stretches, so making gaps
more expensive truncates them while leaving genuine compact alignments alone.

## Conclusions

1. **The matrix mismatch is not costing sensitivity.** Refitting the matrix, background and lambda specifically
   for ESM3Di's output distribution recovers none of the gap — it is slightly *worse* on the honest
   leave-one-family-out split, and even the leaky pooled fit, which is an optimistic bound, does not beat the
   default on the gap set (0.384 against 0.395). At matched background rate the change is within noise
   (+0.8, −0.2, −2.5 pp). **The distribution-mismatch hypothesis, in its testable form, is refuted:** the gap
   is missing information, not a mis-specified scoring model.
2. **The null survives a gap-penalty sweep**, so it is not an artifact of leaving the penalties at Foldseek's
   defaults while the matrix scale changed.
3. **The practical fix is `--gap-open 12`, not a refitted matrix.** It cuts false positives by 3-4x for a
   sensitivity change of 0.001 or less, against the refit's 0.013 and masking's 0.060. If anything ships to
   address the spurious hits, it should be this.

## Limitations

The leave-one-family-out matrices are fitted on two families only and transfer imperfectly (the
*Picornaviridae*-heldout matrix has the lowest agreement with Foldseek's, Pearson 0.757, and the largest
degradation), which is why the pooled fit is reported alongside as an upper bound. Correspondences come from
ColabFold/AlphaFold2 3Di alignments at E < 1e-3, so regions the structures cannot align are not represented.
Gap penalties were left at Foldseek's defaults and not re-tuned for the new matrix scale.

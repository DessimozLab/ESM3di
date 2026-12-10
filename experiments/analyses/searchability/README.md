# What makes a predicted 3Di string searchable?

**Question.** ESM3Di is trained with a per-residue loss and reported with a per-residue number (identity to
structure-derived 3Di; MetaVR 0.61). The distant-homologue benchmarks showed that this does not track search
performance: rhabdovirus N has the lowest per-residue agreement of its family and no search gap, while
rhabdovirus P has the highest and the largest gap
([phylogeny/viro3d](../phylogeny/viro3d/README.md)). Which property of a predicted 3Di string does predict it?

**Notebook:** [three_di_searchability.ipynb](three_di_searchability.ipynb). Inputs are the 3Di databases of the
*Flaviviridae*, *Rhabdoviridae* and *Picornaviridae* benchmarks, re-searched all-vs-all with the alignment
strings kept (`--format-output ...,qaln,taln`; same settings otherwise). The Foldseek 3Di substitution matrix is
[mat3di.out](mat3di.out). Alignments are written to `/scratch/fweikert/searchable` (not tracked, ~740 MB).

**Metrics**, per protein class (13 classes, 3 families, 1,544 proteins):

| | |
|---|---|
| identity | share of residues whose predicted state equals the structure-derived state |
| substitution retained | mean 3Di substitution score of (predicted, reference) over that of (reference, reference) — identity softened by how close the wrong states are |
| alignment recovery | over distant-homologue pairs, the share of residue correspondences in the **structure** 3Di alignment that the **predicted** 3Di alignment reproduces |

**Target:** the *gap*, i.e. sensitivity up to the first false positive of structure 3Di minus that of ESM3Di.
It isolates what ESM3Di loses against its own teacher, separately from how hard the protein is for everyone.

## Results (2026-11-25)

[results/searchability_metrics.csv](results/searchability_metrics.csv),
[results/searchability_correlations.csv](results/searchability_correlations.csv), figure
`figures/three_di_searchability.{pdf,png}`.

| Family | Protein | Gap | identity | substitution retained | **alignment recovery** |
|---|---|---|---|---|---|
| Picorna | 2C | 0.000 | 0.698 | 0.667 | 0.793 |
| Picorna | 3C | 0.000 | 0.602 | 0.641 | 0.767 |
| Picorna | 3D | 0.000 | 0.632 | 0.644 | 0.893 |
| Picorna | VP1 | 0.000 | 0.521 | 0.549 | 0.611 |
| Rhabdo | N | 0.002 | 0.358 | 0.140 | 0.534 |
| Rhabdo | G | 0.004 | 0.408 | 0.195 | 0.352 |
| Picorna | 2B | 0.008 | 0.672 | 0.566 | 0.383 |
| Picorna | 3A | 0.048 | 0.782 | 0.729 | 0.469 |
| Flavi | E | 0.190 | 0.386 | 0.213 | 0.282 |
| Flavi | E1 | 0.306 | 0.477 | 0.279 | 0.352 |
| Rhabdo | M | 0.422 | 0.401 | 0.225 | 0.272 |
| Rhabdo | P | 0.597 | 0.535 | 0.388 | 0.143 |
| Flavi | E2 | 0.714 | 0.339 | 0.111 | 0.178 |

Spearman against the gap: **alignment recovery -0.95**, substitution retained -0.51, identity -0.45
(Pearson -0.74, -0.54, -0.47). Against absolute ESM3Di sensitivity: +0.82, +0.30, +0.18.

## Conclusion

The per-residue measures the model is trained and reported on explain little of the gap, and in places point the
wrong way: rhabdovirus P has the highest identity of its family and the worst recovery and largest gap;
picornavirus 3A has the highest identity of all 13 classes and middling recovery. Weighting by substitution cost
barely improves matters (-0.51 against -0.45), so a substitution-weighted per-residue loss is unlikely to be the
lever.

What predicts the gap is whether two homologues still line up the same way once their 3Di are predicted rather
than measured. That is a pairwise property. It does not by itself demand a pairwise loss — a better
representation would raise recovery as well — but it does mean per-residue accuracy is a poor quantity to
optimise and a poor one to monitor.

**Practical use.** Alignment recovery should be the development metric for the retraining pilots, with identity
demoted to a diagnostic. It is per protein, continuous, needs only reference structures for homologous pairs plus
one Foldseek run on the predicted 3Di, and — unlike sensitivity — it does not saturate: picornavirus 2C, 3C, 3D
and VP1 all sit at sensitivity exactly 1.000 while their recovery spans 0.611 to 0.893.

**Caveats.** Thirteen protein classes clustered in three families, so the points are not independent.
Recovery and sensitivity both derive from Foldseek alignments of the same predicted 3Di, so they are not fully
independent; recovery is informative because it is scored against the structure's alignment as external ground
truth. The reference alignment is a 3Di alignment of the structure-derived states, not a TM-align superposition.

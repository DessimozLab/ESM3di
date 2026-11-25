# Prior-corrected decoding of ESM3Di 3Di states

**Question.** ESM3Di's predicted 3Di use fewer distinct states than 3Di from structures (lower state entropy),
which could weaken Foldseek searches. Does correcting for the training state frequencies at inference,
without retraining, improve homology search?

**Method.** The released model outputs per-residue probabilities over the 20 states and takes the most
likely one. Here each residue is decoded as `argmax_s log p(s | sequence) - tau * log prior(s)`, with the
prior from the BFVD training labels (`benchmarks/quality/bfvd_3di_freq_matrix.tsv`). tau = 0 is the
released decoding, tau = 1 removes the prior completely. Probabilities are computed once per dataset with
the released weights and decoded for every tau ([prior_decoding.py](prior_decoding.py)); the searches and
scores are in [evaluate_searches.py](evaluate_searches.py), with the settings of the original benchmarks:

- *Flaviviridae* E, E1, E2 glycoproteins (626, as in `phylogeny/flaviviridae/flaviviridae_group_auc.ipynb`):
  Foldseek all-vs-all as in `esm3di foldtree`; distant homologues (same protein, other group) against
  pairs of different proteins.
- SCOPe viral subset: a random 4,000 of the 15,966 domains (seed 0), all-vs-all as in
  `benchmarks/quality/scope_family.ipynb`; sensitivity up to the first false positive, scored by a
  reimplementation that reproduces that notebook's per-query values exactly.
- MetaVR: a random 3,000 of the 10,000 proteins (seed 0), positional identity to AF3-derived 3Di.

tau = 0 reproduces the released predictions (99.97% of residues; the rest are near-ties flipped by storing
probabilities in float16). Intermediate files are in `/scratch/fweikert/state_prior_decoding` (not tracked).

## Results (2026-11-18)

*Flaviviridae* glycoproteins ([results/flaviviridae_tau_sweep.csv](results/flaviviridae_tau_sweep.csv);
AlphaFold2 3Di: entropy 3.3-3.9 bits, distant-homologue AUC 0.976, sensitivity 0.848):

| tau | entropy (bits) | identity to AF2 3Di | distant homologues AUC (E-value) | sensitivity to 1st FP | groups within protein AUC (fident) | other-protein pairs at E < 1e-3 |
|---|---|---|---|---|---|---|
| 0 | 2.57 | 0.399 | 0.875 | 0.462 | 0.831 | 39 |
| 0.25 | 3.15 | 0.393 | 0.893 | 0.464 | 0.822 | 254 |
| 0.5 | 3.74 | 0.363 | 0.893 | 0.425 | 0.806 | 1,424 |
| 0.75 | 4.04 | 0.312 | 0.838 | 0.285 | 0.792 | 14,412 |
| 1.0 | 4.09 | 0.262 | 0.796 | 0.246 | 0.788 | 30,271 |
| 1.5 | 3.99 | 0.192 | 0.779 | 0.244 | 0.788 | 44,765 |

SCOPe viral subset, sensitivity up to the first false positive ([results/scope_tau_sweep.csv](results/scope_tau_sweep.csv),
[results/scope_references.csv](results/scope_references.csv)):

| | entropy (bits) | identity to structure 3Di | family | superfamily | fold |
|---|---|---|---|---|---|
| ESM3Di tau = 0 | 3.29 | 0.495 | 0.909 | 0.392 | 0.004 |
| ESM3Di tau = 0.25 | 3.62 | 0.490 | 0.908 | 0.391 | 0.005 |
| ESM3Di tau = 0.5 | 3.97 | 0.474 | 0.902 | 0.381 | 0.005 |
| ESM3Di tau = 1.0 | 4.22 | 0.414 | 0.898 | 0.369 | 0.006 |
| ProstT5 | | | 0.896 | 0.365 | 0.010 |
| Foldseek (structures) | | | 0.926 | 0.398 | 0.014 |

MetaVR identity to AF3 3Di (AF3 entropy 3.60 bits): tau 0: 0.609 (entropy 3.22), 0.25: 0.600 (3.50),
0.5: 0.580 (3.77), 1.0: 0.506 (4.10).

## Conclusion

Prior correction raises the state entropy to that of structure-derived 3Di (tau of about 0.25-0.5) but does
not improve search. The only gain, the distant-homologue AUC on the glycoproteins (0.875 to 0.893 at
tau 0.25), comes with unchanged sensitivity up to the first false positive (0.462 to 0.464), six times more
significant hits between different proteins (39 to 254) and a lower group AUC; on SCOPe every level is
flat or lower. Beyond tau 0.5 everything degrades. The low entropy is therefore not what limits search:
the released decoding (tau = 0) stays, and the information missing for distant homologues is not in the
model's probabilities, which points to the training labels and objective rather than the decoding.

On this SCOPe subset ESM3Di at tau = 0 is already close to Foldseek on experimental structures at family
and superfamily level (0.909 and 0.392 against 0.926 and 0.398). Fold-level sensitivities are near zero for
every method, including structures, so that level does not separate methods here.

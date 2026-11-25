# Iterative profile search with predicted 3Di

**Question.** Should users search with ESM3Di 3Di using Foldseek iterative profile search
(`--num-iterations`) to find distant homologues? Pairwise search compares two 3Di strings with a fixed
substitution matrix. A profile search builds position-specific scores from the hits of round 1 (E < 1e-3) and
searches again, so homologues can be reached through intermediate ones.

**Method** ([profile_search.py](profile_search.py)). The *Flaviviridae* E/E1/E2 glycoprotein benchmark of
`phylogeny/flaviviridae/flaviviridae_group_auc.ipynb`: 626 sequences, all-vs-all with `--alignment-type 2
-e inf`, distant homologues (same protein, other group; 43,204 pairs) against pairs of different proteins
(124,504 pairs). Foldseek 10 ignores `--exhaustive-search` in iterative mode, so one iteration with the same
k-mer prefilter is included as a like-for-like baseline (99.2% of all pairs pass the prefilter). Later rounds
only add pairs not found in round 1. The ESM3Di database is the tau = 0 decoding from
[state_prior_decoding](../state_prior_decoding/README.md), which reproduces the released predictions.

## Results (2026-11-18)

[results/flaviviridae_profile_search.csv](results/flaviviridae_profile_search.csv)

| 3Di | search | distant AUC (E-value) | sensitivity to 1st FP | distant pairs E < 1e-3 | other-protein pairs E < 1e-3 |
|---|---|---|---|---|---|
| AlphaFold2 | exhaustive | 0.976 | 0.848 | 27,145 | 0 |
| AlphaFold2 | 1 iteration | 0.972 | 0.846 | 27,141 | 0 |
| AlphaFold2 | 2 iterations | 0.986 | 0.926 | 41,557 | 8,026 |
| AlphaFold2 | 3 iterations | 0.972 | 0.612 | 42,633 | 31,197 |
| ESM3Di | exhaustive | 0.875 | 0.462 | 16,852 | 39 |
| ESM3Di | 1 iteration | 0.868 | 0.458 | 16,842 | 39 |
| ESM3Di | 2 iterations | 0.714 | 0.371 | 42,909 | 115,410 |
| ESM3Di | 3 iterations | 0.711 | 0.327 | 43,145 | 122,173 |
| ESM3Di tau = 0.25 | 2 iterations | 0.811 | 0.402 | 42,807 | 93,436 |
| ESM3Di tau = 0.5 | 2 iterations | 0.855 | 0.185 | 42,238 | 65,988 |
| ProstT5 | exhaustive | 0.846 | 0.342 | 9,347 | 22 |
| ProstT5 | 1 iteration | 0.816 | 0.325 | 9,311 | 22 |
| ProstT5 | 2 iterations | 0.780 | 0.433 | 42,907 | 102,265 |
| ProstT5 | 3 iterations | 0.769 | 0.385 | 43,185 | 117,732 |

## Conclusion

Profile search is not advisable with predicted 3Di. After two iterations nearly every pair becomes
significant: 93% of the different-protein pairs for ESM3Di (115,410 of 124,504) and 82% for ProstT5. The E-values
then no longer separate homologues from non-homologues, and the AUC falls from 0.868 to 0.714. Higher-entropy
decoding (tau 0.25-0.5) reduces this drift but does not prevent it. Even AlphaFold2 3Di gains only at two
iterations (sensitivity 0.85 to 0.93, at the cost of 8,026 significant different-protein pairs) and drifts at
three.

The fixed-matrix pairwise search used by `esm3di` is the right default. The family information that makes
AlphaFold2 3Di better on these proteins is in the structures, through AlphaFold2's MSA, and cannot be added
afterwards by profile search over predicted 3Di. This closes the glycoprotein gap as an inference-time
question: the decoding, the training labels and the search mode have now been ruled out
([state_prior_decoding](../state_prior_decoding/README.md),
[training_label_quality](../training_label_quality/README.md)).

Caveat: "different protein" pairs (E vs E1/E2) are not guaranteed to be non-homologous. Class II fusion
proteins share beta-rich domains, so some profile "false positives" may be distant structural similarity. Even if
some are, the practical conclusion stands: with 93% of the different-protein pairs significant, the E-value no
longer ranks hits usefully, while pairwise search keeps them almost all non-significant (39).

# Sequence profile baselines for the distant-homologue benchmarks (2026-11-19)

**Question.** The distant-homologue benchmarks (*Flaviviridae* glycoproteins, *Rhabdoviridae* N/P/M/G) compared
3Di searches only with pairwise MMseqs2, while sequence-based discovery in practice uses profiles built from the
query's homologues and links distant sequences through intermediate ones. How much of the 3Di advantage remains
against such searches? ([sequence_profile_baselines.py](sequence_profile_baselines.py); results in
`results/sequence_profile_baselines*.csv`.)

**Method.** Two profile baselines on the same pairs and scores as the benchmark notebooks: MMseqs2 iterative
profile search (3 iterations, `--prefilter-mode 2 -e inf`) and jackhmmer (HMMER 3.4, 3 iterations, `--max`,
inclusion E < 1e-3). Both iterate against the benchmark set itself (600 sequences with many members of every
protein), a densely sampled closed world. "ESM3Di or jackhmmer" takes per pair the better of the two E-values.
The existing methods reproduce the published numbers of both notebooks exactly.

| | *Flaviviridae* AUC | sensitivity to 1st FP | *Rhabdoviridae* AUC | sensitivity to 1st FP |
|---|---|---|---|---|
| structure 3Di (AlphaFold2 / ColabFold) | 0.976 | 0.848 | 0.986 | 0.943 |
| ESM3Di | 0.875 | 0.461 | 0.951 | 0.735 |
| ProstT5 | 0.846 | 0.342 | 0.916 | 0.604 |
| MMseqs2 (pairwise) | 0.774 | 0.345 | 0.845 | 0.559 |
| MMseqs2 profile | 0.781 | 0.439 | 0.906 | 0.678 |
| jackhmmer | **0.923** | **0.716** | 0.929 | **0.749** |
| ESM3Di or jackhmmer | 0.959 | 0.794 | 0.965 | 0.811 |

ESM3Di - jackhmmer: -0.048 (-0.071 to -0.024) in the *Flaviviridae*, +0.022 (0.006 to 0.038) in the
*Rhabdoviridae*. ESM3Di stays ahead of MMseqs2 profile search in both (+0.093, +0.045). False positives at
E < 1e-3 among pairs of different proteins: ESM3Di 38 / 135, jackhmmer 92 / 6.

Sensitivity to the first false positive by protein:

| | ESM3Di | jackhmmer | ESM3Di or jackhmmer | structure 3Di |
|---|---|---|---|---|
| *Flaviviridae* E | **0.759** | 0.484 | 0.785 | 0.949 |
| *Flaviviridae* E1 | 0.454 | **0.897** | 0.866 | 0.761 |
| *Flaviviridae* E2 | 0.094 | **0.824** | 0.732 | 0.808 |
| *Rhabdoviridae* N | **0.995** | 0.845 | 0.993 | 0.997 |
| *Rhabdoviridae* G | **0.984** | 0.966 | 0.987 | 0.987 |
| *Rhabdoviridae* M | 0.563 | **0.790** | 0.821 | 0.985 |
| *Rhabdoviridae* P | 0.101 | 0.136 | 0.160 | 0.698 |

**Conclusion.** Against a profile search, the advantage of ESM3Di is not general. jackhmmer is better overall on
the *Flaviviridae* and about level on the *Rhabdoviridae*; MMseqs2 profiles stay behind ESM3Di. The two kinds of
search succeed on different proteins: ESM3Di on well-folded proteins whose sequences have diverged most (E, N,
G), jackhmmer on proteins where ESM3Di's 3Di are poor (E1, E2, M), where it even matches or exceeds structure 3Di
(E1, E2). Combined, they recover most of the gap to structure 3Di (*Flaviviridae* 0.959, *Rhabdoviridae* 0.965).
The case for ESM3Di in discovery is therefore complementarity with profile search and speed (a single pairwise
search instead of iterated profiles), not replacement.

Caveats: jackhmmer iterates against the benchmark set only, where every protein has many members from other
groups to build a profile from; against a large database (UniRef) it would have more intermediates but would be
far slower and more exposed to profile drift. ESM3Di is used pairwise (profile search with predicted 3Di makes
it worse, see above), so the comparison is a single-sequence search against an iterated profile search.

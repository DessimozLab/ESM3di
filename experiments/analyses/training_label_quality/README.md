# Training-label quality for the Flaviviridae glycoproteins

**Question.** ESM3Di trails AlphaFold2 3Di at detecting distant homologues among the Flaviviridae E/E1/E2
glycoproteins. Is that because the BFVD v2 training labels for these proteins (often polyprotein chunks with
low pLDDT) disagree with the mature-protein structures, so that the model learns poor labels?

**Method** ([label_check.py](label_check.py)). Each glycoprotein residue is mapped to its closest BFVD v2
entry (MMseqs2 `search -s 7.5 -e 1e-3 -a`). Then three 3Di are compared at each position: the BFVD label, the
AF2 3Di of the mature protein and the ESM3Di prediction. Per-residue BFVD pLDDT comes from the BFVD v2 CIFs,
fetched with range requests on `cif.tar` for the 383 matched entries. The training loss ignores pLDDT < 50,
weights 50-60 by 0.4 and >= 60 by 0.9 (`training/src/esm3di_training/losses.py`). Intermediate files are in
`/scratch/fweikert/label_check`.

## Results (2026-11-18)

96% of residues have a BFVD v2 label; 71% are in the loss (pLDDT >= 50).

| residues | ESM3Di vs AF2 | label vs AF2 | ESM3Di vs label | n |
|---|---|---|---|---|
| all | 0.387 | | | 196,508 |
| labelled, in the loss | 0.383 | 0.590 | 0.363 | 139,746 |
| identity >= 98%, BFVD and AF2 pLDDT >= 90 | 0.370 | 0.883 | 0.373 | 1,431 |

Label-AF2 agreement rises with BFVD pLDDT (0.31 below 50 up to 0.75 at >= 90) and with hit identity. ESM3Di's
agreement with either one stays flat at 0.36-0.43 in every bin
([results/label_agreement_by_identity_and_plddt.csv](results/label_agreement_by_identity_and_plddt.csv)).
Polyprotein-chunk labels are worse than single-entry ones: they are less often in the loss (55-77% vs
75-89%) and agree less with AF2 (E 0.50 vs 0.56, E2 0.36 vs 0.48).

Per sequence ([results/label_agreement_vs_detection.csv](results/label_agreement_vs_detection.csv)): the
quartile with the worst label-AF2 agreement has the largest AF2 - ESM3Di AUC gap (0.095 vs 0.043-0.053).
Overall the correlation is weak (Spearman -0.22) and changes sign for E2.

## Conclusion

The model does not reproduce its training labels on these proteins. Where the labels are clean (near-identical
entry, both structures pLDDT >= 90, label = AF2 at 0.88), ESM3Di still matches only 37%. Poor polyprotein labels
exist and contribute a little (worst quartile), but the main limit is how well the model fits these
sequences. Relabelling alone would therefore not close the gap.

## Is this general underfitting? (follow-up, same day)

ESM3Di accuracy against BFVD v2 labels (nearly all training entries) for 1,000 random entries vs the 383
entries matched by the glycoproteins (`/scratch/fweikert/label_check/train_acc.py`,
[results/training_label_accuracy.csv](results/training_label_accuracy.csv)):

| BFVD pLDDT | random BFVD | glycoprotein-matched |
|---|---|---|
| < 50 | 0.469 | 0.463 |
| 50-70 | 0.522 | 0.459 |
| 70-90 | 0.561 | 0.418 |
| >= 90 | 0.608 | 0.391 |

On typical entries accuracy rises with label confidence (per-entry median 0.66 at pLDDT >= 70). On the
glycoprotein entries it *falls*, so the confidently folded parts of these proteins are what the model cannot
predict. The training report agrees: train and validation loss are almost equal (1.25 vs 1.30), so the model
does not memorise labels in general. The glycoproteins are a specific blind spot, not a sign of overall
underfitting.

It is not specific to ESM3Di either. On the 626 glycoproteins ProstT5 matches AF2 3Di less often than ESM3Di
does (0.345 vs 0.387), while ProstT5 and ESM3Di agree with each other at 0.653. Two single-sequence models
trained on very different data (AFDB vs BFVD) converge on the same answer, and the MSA-based AF2 structures
differ from it. These fusion glycoproteins are hard to predict from one sequence. Neither cleaner labels nor a
larger model trained on more single-sequence data is likely to close the gap; ProstT5 had both and does worse.

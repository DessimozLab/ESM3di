# Does native polyprotein context improve ESM3Di's flavivirus glycoprotein predictions?

**Question.** In BFVD the flavivirus glycoproteins appear largely as **fragments of long polyproteins**, so
that is the context the model was trained in, while every benchmark and every user queries the **cleaved
mature protein**. If the model learned these regions conditioned on their neighbours, stripping that context
would put it out of distribution — an inference-time artifact with a cheap fix, rather than a model defect.

**Method** ([context_test.py](context_test.py)). Flavivirus polyproteins were reconstructed from the ICTV
segment export in [polyprotein_cut](../polyprotein_cut/) (124 entries, median 3,405 residues; unannotated gaps,
median 15 residues, filled with `X`). 113 of the 613 benchmark glycoproteins match a reconstructed polyprotein
as an exact substring — 41 E, 41 E2, 31 E1 — so each has native flanking sequence *and* an AlphaFold2 reference
3Di for the mature protein.

Each protein is then predicted five times with increasing native context: 0, 100, 250, 500 flanking residues
each side, and the whole polyprotein. The released predictor windows long inputs with 128-residue overlap, so
full polyproteins are handled natively. The glycoprotein's own positions are extracted each time and scored
against the same reference. Flank 0 is the current benchmark setting and reproduces the published number
(0.392 here against 0.387 published), which validates the setup.

## Results (2026-12-02)

[results/context_sweep.csv](results/context_sweep.csv)

| flanking context | mean input length | agreement with reference | coil fraction |
|---|---|---|---|
| 0 (current) | 344 | **0.3919** | 0.451 |
| 100 | 539 | **0.3920** | 0.428 |
| 250 | 821 | **0.3885** | 0.421 |
| 500 | 1,168 | **0.3898** | 0.418 |
| whole polyprotein | 3,400 | **0.3888** | 0.413 |

By class, agreement with the reference:

| | 0 | 100 | 250 | 500 | whole polyprotein |
|---|---|---|---|---|---|
| E | 0.368 | 0.381 | 0.378 | 0.378 | 0.378 |
| E1 | 0.510 | 0.501 | 0.497 | 0.500 | 0.497 |
| E2 | 0.327 | 0.321 | 0.317 | 0.318 | 0.318 |

## Conclusions

1. **The context hypothesis is eliminated.** Agreement is flat across a tenfold range of context — 0.3885 to
   0.3920, a spread of 0.0035 — and supplying the *entire* polyprotein does not help. E gains 0.013, E1 and E2
   lose 0.009 and 0.009. The deficit is not an inference-time context artifact, and there is no cheap
   preprocessing fix here.
2. **The model does use the context; the context just does not carry what is missing.** Coil over-prediction
   falls consistently as context grows — E from 0.474 to 0.410, E1 from 0.317 to 0.284, E2 from 0.529 to 0.513.
   So the input genuinely changes the output and reduces hedging, yet accuracy does not move. The model becomes
   less uncertain without becoming more correct.
3. **This removes a confound from the training-label finding.** The result in
   [training_label_quality](../training_label_quality/README.md) — that accuracy against BFVD labels *falls*
   as those labels become more confident on these proteins (0.463 at pLDDT < 50 down to 0.391 at >= 90), while
   it *rises* on typical entries (0.469 to 0.608) — was open to the objection that the labels came from
   polyprotein fragments while evaluation used mature proteins. Context is now shown not to matter, so that
   objection falls and the inversion stands unconfounded.

**What it does not rule out.** Only the *inference-side* half of the polyprotein concern is closed. The
*training-side* half — that BFVD's labels for these families are low-confidence polyprotein fragments, with up
to 45% of their residues excluded from the loss by the pLDDT < 50 mask, where high-confidence mature-protein
structures exist elsewhere — is untouched by this experiment and remains live.

**Scope.** Flaviviridae only. Rhabdovirus M and P are not polyprotein-derived, so this could never have
explained 2 of the 5 failing classes.

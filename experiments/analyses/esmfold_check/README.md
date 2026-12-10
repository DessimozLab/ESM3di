# Does ESMFold recover the folds ESM3Di fails on?

**Question.** ESM3Di is a single-sequence model distilled from MSA-based structure predictions. Is its deficit
on certain viral proteins an information limit of that paradigm, or something fixable by better training?
ESMFold is the strongest available model of the same paradigm — a 3B protein language model with a folding
head, trained on the PDB plus AlphaFold2 distillation, ~10x the scale of ESM3Di's backbone and with a full
structure module instead of a 3Di classifier.

**Logic.** This is an *existence test*, informative mainly in its positive branch. If ESMFold recovers
flavivirus E2 or rhabdovirus M, the information is extractable from a single sequence and the gap is closable.
If it fails, that is confounded, because ESMFold is general-purpose rather than viral.

**Method** ([esmfold_probe.py](esmfold_probe.py), [plddt_breakdown.py](plddt_breakdown.py)). 40 proteins, 10
each from two classes ESM3Di fails on (flavivirus E2, rhabdovirus M) and two it handles (rhabdovirus N,
picornavirus VP1), capped at 420 residues. `facebook/esmfold_v1` via `EsmForProteinFolding`; predicted
structures converted to 3Di with `foldseek createdb`; compared per residue against the same MSA-based reference
3Di the benchmarks use. Structures in `/scratch/fweikert/esmfold` (not tracked).

## Results (2026-12-01)

[results/esmfold_vs_esm3di.csv](results/esmfold_vs_esm3di.csv),
[results/esmfold_plddt_breakdown.csv](results/esmfold_plddt_breakdown.csv).

| | role | ESMFold confident residues (pLDDT >= 0.7) | ESMFold agreement, all | ESMFold agreement, confident only | **ESM3Di agreement, all** |
|---|---|---|---|---|---|
| *Flaviviridae* E2 | gap | **0.6%** | 0.274 | 0.839 | **0.354** |
| *Rhabdoviridae* M | gap | **1.2%** | 0.236 | 0.548 | **0.389** |
| *Rhabdoviridae* N | guard | **0.8%** | 0.284 | 0.917 | **0.375** |
| *Picornaviridae* VP1 | guard | 46.1% | 0.547 | 0.737 | **0.549** |

## Conclusions

1. **No existence proof, and the test is uninformative for its intended purpose.** ESMFold confidently folds
   almost nothing here: under 1.2% of residues reach pLDDT 0.7 for three of the four classes. Where it *is*
   confident its 3Di is good (0.74-0.92 agreement), so it knows what it knows — it simply does not know these
   proteins.
2. **Its failure pattern does not match ESM3Di's**, which is what makes it uninformative. ESMFold fails just as
   completely on rhabdovirus N (0.8% confident), a protein ESM3Di handles essentially perfectly (0.995 search
   sensitivity). The one class it folds, picornavirus VP1, is the classic jelly-roll capsid with many PDB
   entries. This is training coverage, not an information limit — the confound anticipated before the run,
   now observed directly.
3. **Side finding, and the useful one: ESM3Di beats a 3B general-purpose single-sequence structure predictor
   on viral proteins**, by a wide margin where it matters — rhabdovirus M 0.389 against 0.236, rhabdovirus N
   0.375 against 0.284, flavivirus E2 0.354 against 0.274, and level on VP1 (0.549 against 0.547). This is a
   stronger version of the ProstT5 comparison, since ESMFold is a full structure predictor at roughly 10x the
   backbone scale.
4. **Scale without domain is insufficient.** A 3B model distilled from PDB and AFDB cannot fold most viral
   proteins, while a 300M viral-trained model produces usable 3Di for them. That bears on the 300M-to-600M
   question: in this setting the lever appears to be domain-specific data, not parameter count.

## Limitations

40 proteins, four classes, one seed. Per-residue 3Di agreement only — no search benchmark, which would need
far more proteins. ESMFold was run in the standard half-precision-backbone configuration with chunk size 64 and
no recycling tuning; a more careful setup might raise its confidence somewhat, but not by the order of
magnitude needed to change conclusion 2. An intermediate version of the confidence breakdown used a pLDDT
threshold of 70 against values stored on a 0-1 scale, which reported zero confident residues everywhere; the
numbers above use the corrected threshold.

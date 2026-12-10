# Analysis and experiment index

These are research records rather than independently packaged pipelines.
Each linked README describes the question, available inputs, methods, outputs,
and limitations supported by the archived files. Consult it before interpreting
saved notebook figures or attempting a rerun.

| Experiment or archive | Documentation |
|---|---|
| Structural classification and alignment benchmarks | [quality](../../benchmarks/quality/README.md) |
| Speed benchmarks | [speed](../../benchmarks/speed/README.md) |
| Proteome-scale search material | [proteomes](../../benchmarks/proteomes/README.md) |
| Monophyly scoring, large-tree visualization and taxonomy preparation | [phylogeny](phylogeny/README.md) |
| HIV mutation analyses | [HIV_mutations](HIV_mutations/README.md) |
| Ebola protein analyses | [ebola_data](ebola_data/README.md) |
| Flavivirus analyses | [flavi_redo](flavi_redo/README.md) |
| Polyprotein cleavage prediction | [polyprotein_cut](polyprotein_cut/README.md) |
| Distant-homologue benchmarks on Viro3D models (Rhabdoviridae, Picornaviridae, Orthoherpesviridae; Paramyxoviridae, Phenuiviridae and Papillomaviridae screened out) | [phylogeny/viro3d](phylogeny/viro3d/README.md) |
| **Unified distant-homologue benchmark across six families (2,536 proteins), with ROC AUC, AUPRC and per-protein detail** | [distant_homology](distant_homology/README.md) |
| Prior-corrected decoding of 3Di states (tau sweep) | [state_prior_decoding](state_prior_decoding/README.md) |
| Training-label quality for the Flaviviridae glycoproteins | [training_label_quality](training_label_quality/README.md) |
| Cheap checks before retraining (MLM evaluation re-read, MSA depth, BFVD v3 novelty); the evaluation suite and the retraining-versus-applications decision | [retraining_design](retraining_design/README.md), [EVALUATION.md](retraining_design/EVALUATION.md), [DECISION.md](retraining_design/DECISION.md) |
| What makes a predicted 3Di string searchable (alignment recovery vs per-residue identity) | [searchability](searchability/README.md) |
| Composition bias in predicted 3Di: the origin of ESM3Di's spurious cross-protein hits, and whether masking fixes them | [composition_bias](composition_bias/README.md) |
| Do ESM3Di clusters match structure-derived clusters? (Viro3D, 54,493 proteins) | [cluster_comparison](cluster_comparison/README.md) |
| Refitting the Foldseek 3Di substitution matrix, background and lambda for predicted 3Di | [substitution_matrix](substitution_matrix/README.md) |
| Capacity probe: can a frozen backbone express the gap-set proteins' 3Di at all? | [capacity_probe](capacity_probe/README.md) |
| ESMFold as a single-sequence existence test, and ESM3Di against a 3B general structure predictor | [esmfold_check](esmfold_check/README.md) |
| Does native polyprotein context improve the Flaviviridae glycoprotein predictions? | [polyprotein_context](polyprotein_context/README.md) |
| Iterative profile search with predicted 3Di; sequence profile baselines (MMseqs2, jackhmmer) for the distant-homologue benchmarks | [profile_search](profile_search/README.md) |
| Metagenomic structural trees: fast structure-aware alignment, tree construction and drawing | [phylogeny/metagenomic_trees](phylogeny/metagenomic_trees/README.md) |
| PDN data archive | [PDN_Data](PDN_Data/README.md) |
| Historical training configurations | [legacy_configs](legacy_configs/README.md) |
| Batch training and evaluation launchers | [scripts](scripts/README.md) |
| Archived training curves | [checkpoints_notebook](checkpoints_notebook/README.md) |
| Scratch outputs and exported remote code | [scratch](scratch/README.md) |

## Findings register

[FINDINGS.md](FINDINGS.md) lists each question investigated between 2026-11-26 and 2026-12-07 with its
result, the folder holding the analysis, and how strongly the result supports an answer.

## Interpreting historical results

The old 3Di training runs named `esm3di_from_mlm` did **not** load the intended
MLM backbone weights. Their results can characterize the old trained models,
but cannot establish that preceding 3Di training with MLM improved performance.
The fixed MLM-to-3Di rerun uses separate checkpoint directories and must be
evaluated independently.

Saved notebook outputs are historical observations, not newly reproduced
results. Many analyses depend on local databases, external tools, absolute
paths, or checkpoints that are not part of this archive. Moving research files
does not make those dependencies portable.

For current supported usage, see the [repository README](../../README.md).

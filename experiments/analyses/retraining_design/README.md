# Retraining design: cheap checks before committing GPU time

The evaluation suite fixed before any of this is in [EVALUATION.md](EVALUATION.md).

Three short investigations run before any retraining, each meant to confirm or remove one of the candidate
changes (larger backbone, logit weighting by the training state prior, extending BFVD v2 with v3 data). The
fourth and largest, "what makes a predicted 3Di string searchable", has its own folder:
[searchability](../searchability/README.md).

Background: the distant-homologue benchmarks
([phylogeny/viro3d](../phylogeny/viro3d/README.md), `phylogeny/flaviviridae`) place ESM3Di level with
structure-derived 3Di on well-folded proteins and well behind on small, fast-evolving or partly disordered ones
(flavivirus E1/E2, rhabdovirus M and P). Prior-corrected decoding and profile search were already ruled out as
inference-time fixes ([state_prior_decoding](../state_prior_decoding/README.md),
[profile_search](../profile_search/README.md)).

## 1. Was the MLM stage ever evaluated on search? (2026-11-25)

Re-reading [benchmarks/quality/3di_alignment_mlm_vs_3di_only.ipynb](../../../benchmarks/quality/3di_alignment_mlm_vs_3di_only.ipynb)
(run 2026-10-15, 10,000 MetaVR proteins), which compared the historical effectively-3Di-only checkpoint with the
fixed MLM-initialised one and concluded MLM initialisation did not help.

| Metric | 3Di-only | MLM + 3Di | Difference |
|---|---|---|---|
| Positional 3Di identity vs AF3 (macro) | 60.79% | 60.39% | -0.40 pp |
| Identical-entry Foldseek bitscore | 1112.77 | 1104.40 | -0.75% |
| Per-protein wins, identity | 4,850 | 3,868 | 1,282 ties |
| Per-protein wins, bitscore | 5,419 | 4,128 | 453 ties |

Both metrics are same-protein fidelity: they align the predicted 3Di of a protein against the AF3 3Di of that
same protein. The bitscore is identity softened by the substitution matrix, which
[searchability](../searchability/README.md) measures at Spearman -0.51 against the search gap, next to -0.95 for
alignment recovery. **No homology-search measure was used.**

The difference is small and negative, so no large hidden gain is implied, but the win/loss split is near even
(MLM won 39-41% of proteins) and the notebook itself states this is not a causal ablation, since the two
trainers also differ in training truncation. Conclusion: the MLM stage — i.e. viral-specific continued
pretraining, the direct remedy for a pretraining-coverage deficit — was written off on an uninformative
evaluation and should be re-tested on the distant-homologue benchmarks.

Re-testing needs no training: inference with both existing checkpoints on the 1,544 benchmark proteins, the
Foldseek searches, then per-protein sensitivity and alignment recovery. About 20 minutes. It is blocked only on
file access: `checkpoints/esm3di_from_mlm/epoch_5.pt` and `checkpoints/esm3di_from_mlm_fixed/epoch_5.pt` live
under `/home/dmoi/projects/ESM3di`, which is not mounted on this cluster.

### The stage-1 MLM backbone, inspected (2026-12-01)

`/scratch/fweikert/MLM_only` holds `mlm_bfvd_esmpp_small_fixed`: ESM++ small (ESM C 300M, 30 layers, hidden
960, 333 M parameters) continued-pretrained with masked-LM on BFVD viral sequences — 3 epochs, 237,090 steps,
full fine-tune (no LoRA), lr 2e-5, recorded test loss 2.334 / perplexity 10.32 / accuracy 0.291.

**It is genuine.** All 308 tensors differ from stock `Synthyra/ESMplusplus_small` (median relative change
2.9%, range 2.2–18.7%), so unlike the historical `esm3di_from_mlm` checkpoints this one really did receive
MLM weights. `esm3di._core.checkpoints.load_mlm_model` transfers all 308 with nothing partial or missing.

**It is not a 3Di checkpoint** and cannot be run through [evaluate_checkpoint.py](evaluate_checkpoint.py): it
has the MLM `sequence_head` but no LoRA adapter and no CNN 3Di head. Section 1 still needs
`checkpoints/esm3di_from_mlm_fixed/epoch_5.pt` (and the broken `esm3di_from_mlm/epoch_5.pt` for contrast).

**What it buys: masked-token prediction against stock**, 200 proteins per family, 15% masking, seed 0
([scripts/check_mlm_backbone.py](scripts/check_mlm_backbone.py)):

| | stock accuracy | viral MLM accuracy | change | stock ppl | viral MLM ppl |
|---|---|---|---|---|---|
| *Flaviviridae* glycoproteins (gap set) | 0.113 | 0.134 | +0.021 | 17.6 | 16.3 |
| *Rhabdoviridae* (2 of 4 in the gap set) | 0.119 | 0.125 | **+0.006** | 17.0 | 16.5 |
| *Picornaviridae* (no gap) | 0.220 | 0.302 | **+0.082** | 12.0 | 9.2 |

Viral continued pretraining clearly works — but it improves the backbone **where ESM3Di already matches its
teacher and barely where it fails**. The *Picornaviridae* gain is 4x the *Flaviviridae* gain and 14x the
*Rhabdoviridae* gain. That tempers the hope in section 1 that MLM initialisation is the missing ingredient for
the gap set, though it is backbone-level evidence and does not settle what the 3Di head would do with it.

Also worth noting: the gap-set families are barely predictable at the sequence level at all (accuracy 0.12-0.13
against the *Picornaviridae*'s 0.30). And the recipe used an effective batch of 4 sequences with no gradient
accumulation, which is small for MLM pretraining — worth asking about before treating 3 epochs as converged.

## 2. Does MSA depth predict 3Di quality? (2026-11-25)

Testing the pretraining-coverage hypothesis with ColabFold median MSA depth as a proxy for how well a family is
represented in sequence databases ([scripts/msa_depth_vs_quality.py](scripts/msa_depth_vs_quality.py),
[results/msa_depth_per_class.csv](results/msa_depth_per_class.csv)). 925 individual Viro3D proteins
(*Rhabdoviridae*, *Picornaviridae*); identity measured on reference residues with pLDDT >= 70; depth 2 to 1,550.

Pooled within protein class, rank-normalised inside each class:

| Predictor | Spearman with identity |
|---|---|
| log MSA depth | **+0.069** |
| ColabFold pLDDT | +0.033 |
| Protein length | -0.073 |

Per-class coefficients swing both ways (2C +0.52, 3D +0.48, P +0.50 against 2B -0.31, 3C -0.23, M -0.21). At
class level (n = 10) median depth correlates -0.81 with the gap and +0.89 with alignment recovery, but depth
there is confounded with protein character — ancient well-folded enzymes against short viral-specific proteins
— and there is a direct counterexample: rhabdovirus G has *lower* median depth than M (46 against 58) and a gap
of 0.004 against 0.422.

Conclusion: an individual sequence's homologue count does not predict how well its 3Di is predicted. Family-level
coverage remains possible, since a model learns a fold from the whole family, but the one cleanly testable
prediction came out null. The coverage hypothesis is not confirmed.

## 3. What would BFVD v3 add to the v2 training set? (2026-11-25)

300,000 of the 5,776,417 v3 entries sampled uniformly at random (numpy RNG, seed 0; decile counts 29.7k-30.2k)
and searched against all 351,242 v2 entries with MMseqs2 (`-e 1e-3 --max-seqs 10 -s 7.5`); novelty is the
absence of any v2 hit ([scripts/bfvd_v3_novelty.py](scripts/bfvd_v3_novelty.py)). Sensitivity barely matters:
5.9% novel at `-s 7.5` against 6.8% at `-s 5.7`.

*Sampling note.* A first attempt drew the sample with `shuf --random-source=<(yes 7)`; a constant byte stream
makes `shuf` degenerate, and two deciles of the database received zero entries. Realm composition happened to
survive it (the lookup order is uncorrelated with realm, checked against all 5,776,417 taxids), and every
number below was reproduced on the corrected uniform sample, but the biased draw was discarded.

**5.46% of v3 has no v2 sequence homologue**, which extrapolates to about 316,000 entries, comparable to the
whole of v2. The other 94% is largely redundant: median identity to the best v2 hit is 0.86, and 41% are at
least 90% identical.

But the novel material is in the wrong place
([results/bfvd_v3_novelty_by_realm.csv](results/bfvd_v3_novelty_by_realm.csv),
[results/bfvd_v3_novelty_by_family.csv](results/bfvd_v3_novelty_by_family.csv)):

| Realm | sampled | novel (%) |
|---|---|---|
| Duplodnaviria (tailed phages, herpesviruses) | 101,931 | **12.2** |
| unassigned | 9,064 | 9.9 |
| Varidnaviria | 11,620 | 2.5 |
| Floreoviria | 8,524 | 2.3 |
| Riboviria (all our benchmarks) | 168,626 | **1.5** |

Duplodnaviria supplies 12,467 of the 16,394 novel entries (76%); the top contributing families are phage
(Peduoviridae, Herelleviridae, Straboviridae, Chimalliviridae) plus Retroviridae. For the benchmark families:
*Flaviviridae* 0.1% novel (3 of 2,064), *Paramyxoviridae* 0.2%, *Picornaviridae* 0.5%, *Phenuiviridae* 0.0%,
*Rhabdoviridae* 2.5%.

Realm shares of the full database, for reference: Riboviria 56.3%, Duplodnaviria 33.9%, Varidnaviria 3.8%,
unassigned 3.1%, Floreoviria 2.8%.

The novel entries are also **short**: median 92 residues against 200 for entries that do have a v2 homologue,
mean 122 against 284, and 54% are under 100 residues against 24%. Short proteins without homologues are the
regime where structure prediction is least reliable and where the benchmarks show *both* ESM3Di and structure
3Di failing (picornavirus 2B at 113 residues and 3A at 90 residues: structure-3Di sensitivity 0.29 and 0.28).

Conclusion: extending v2 with v3 would add roughly 316,000 short, homologue-free, probably low-confidence phage
proteins. That is orthogonal to the measured failure and carries a real risk of adding label noise. Drop this
ingredient.

Caveat: no pLDDT filter was applied — the v3 metadata download is rate-limited (HTTP 429) on the BFVD server.
Since novelty implies a shallow MSA, these entries likely have systematically low pLDDT, which would only
strengthen the conclusion.

**Held-out test set.** The 16,394 novel entries were extracted with sequences and reference 3Di
(`/scratch/fweikert/v3novel/novel2_aa.fasta`, `novel2_ss`), and are a genuine out-of-distribution set. Note what
it measures: generalisation to short phage proteins, not to the protein classes the benchmarks cover.

## Where this leaves the three candidate changes

| Ingredient | Status after these checks |
|---|---|
| Larger backbone | Still the leading candidate; untested. Coverage, one of its motivations, gained no support (section 2). |
| Logit weighting by the state prior | Weakened by the probability analysis in [searchability](../searchability/README.md); keep as a cheap ablation arm, not a headline change. |
| Extend v2 with v3 | **Drop** (section 3). |
| Viral continued pretraining (MLM) | **Reopened** (section 1), blocked on a two-file transfer. |

The next step is the frozen-backbone probe, which measures directly whether a representation encodes these
folds, scored by alignment recovery and per-protein search rather than per-residue identity.

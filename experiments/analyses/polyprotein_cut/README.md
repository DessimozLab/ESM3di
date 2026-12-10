# Viral polyprotein cleavage-site comparison

Does the 3Di fine-tuning in ESM3Di produce per-residue representations that transfer better
to a viral task the model was not trained on? Cleavage-site prediction in *Amarillovirales*
polyproteins is the test. The two arms differ only in the embeddings — same sequences,
labels, splits, classifier, hyperparameters and seeds — so this is a representation
comparison, not a claim to be a competitive cleavage predictor.

It is also not a description of the released cutting model, which is trained on all four
genera rather than evaluated leave-one-genus-out.

## Contents

| | |
|---|---|
| `cutsite_esm3di_vs_esmpp_standardised.ipynb` | **Source of Figure 2d.** Leave-one-genus-out, 10 seeds, features z-scored with training-fold statistics. |
| `cutsite_esm3di_vs_esmpp_raw.ipynb` | The same run without standardisation, i.e. the preprocessing the shipped `esm3di cutting` pipeline uses. Sensitivity check. |
| `shipped_cutter_eval.ipynb` | **Performance of the released cutter** (`esm3di-infer cut`), on these 86 records, at several residue tolerances, overall and per genus. Mostly in-sample; see below. |
| `generalisation_ladder.ipynb` | **How far the task generalises, and which embedding carries it.** One head recipe over three embedding arms and five splits of increasing identity separation. |
| `scripts/generalisation_ladder.py` | The runs behind that notebook. |
| `cut_flavi.ipynb` | The original single-seed exploration this analysis grew out of. Kept for provenance; its results are in `results/esm3di_vs_esmpp/`. |
| `scripts/run_comparison.py` | The comparison itself. Both notebooks are thin drivers over it, so they cannot drift from the command line. |
| `scripts/make_paper_figures.py` | Figure 2d, the alternative panels and the supplementary tables. |
| `scripts/cross_genus_identity.py` | Smith-Waterman identity for all 2,704 cross-genus pairs (Methods). |
| `train_all_data.py` | Retrains the cutting heads on the curated 88-record set (see below). |
| `dataset/`, `models/` | ICTV flat files and alignments; the all-data cutting checkpoints. |

Results directories are named after the protocol that produced them:
`results/esm3di_vs_esmpp_standardised/` (Figure 2d), `results/esm3di_vs_esmpp_raw/`, and
`results/esm3di_vs_esmpp/` (the original single-seed run behind `cut_flavi.ipynb`).
`paper/figure2.ipynb` reads `esm3di_vs_esmpp_standardised/roc_curves_by_genus.png` through
its `PANEL_D_IMAGE` constant.

## Performance of the released cutter

`shipped_cutter_eval.ipynb` answers a different question from the comparison above: how precisely does the
cutter **that ships with the package** place cut sites, and is that enough for a pipeline over *Amarillovirales*
genome ORFs? It calls the public CLI (`esm3di-infer cut --cutter-model cactuskid13/ESM3di_Small_MLM_3di`),
so it also checks that a plain `pip install esm3di` reproduces the published behaviour. Results go to
`results/shipped_cutter/`.

The training set can be guessed but not confirmed, so this is in-sample to an unknown degree. The Hub bundle
records 231 sequences, 775,319 residues and 940 sites; the CLUSTAL files in `dataset/` hold exactly 231 rows
and, under the ICTV labelling, 941 sites - but 755,869 residues, 2.5% short, and no combination of the files
here matches all three. The notebook therefore treats the 16 records absent from every alignment as a
*probable* unseen set (section 4), and measures generalisation in a way that does not depend on the training
set at all with `scripts/generalisation_ladder.py` (section 5, and below).

What it reports, at ±0, 1, 2, 3, 5 and 10 residues:

- residue-level AP with dilated labels, as in the comparison above, so the two are on one scale;
- site-level AP, precision and recall after greedy non-maximum suppression (radius 5) and one-to-one
  matching, which is what a pipeline cares about;
- the behaviour of the CLI at its default cutoff of 0.5, and two usable operating points (a tuned
  threshold, and the top-n peaks per protein);
- the 16 records absent from every alignment file, as a probable held-out set.

Anything that requires retraining lives in `generalisation_ladder.ipynb` instead, so this notebook stays
about the artefact that ships.

It runs in a clean environment with nothing from this repository on the path, which is the point:

```bash
conda create -p /scratch/$USER/envs/esm3di_cutter_eval python=3.11 pip
/scratch/$USER/envs/esm3di_cutter_eval/bin/pip install esm3di pandas scikit-learn matplotlib \
  ipykernel nbconvert nbclient
cd experiments/analyses/polyprotein_cut
/scratch/$USER/envs/esm3di_cutter_eval/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=python3 shipped_cutter_eval.ipynb
```

It also runs against an editable checkout; the first cell records which of the two was used. The cutter
takes about 30 s on one A100 for all 86 polyproteins, and the nearest-training-sequence alignments a few
minutes. Per-residue predictions (~290k rows) go to `$CUTTER_EVAL_DIR`, by default under `/scratch`, and
never enter the repository.

Headline: the ranking is usable but the default cutoff is not. At 0.5 the CLI marks 15,632 of 287,411
residues as cut sites, i.e. 6,874 NMS peaks for 803 true sites, so it cuts each polyprotein into thousands of
fragments. Taking the ten highest-scoring peaks per protein instead gives 0.68 precision and 0.73 recall at
±2 over all 86 records. Of the calls that do match a site, 75% are exact and 91% within ±2, so localisation is
sharp where the site is found at all; the limit is which sites are found, not how precisely they are placed.

## Generalisation ladder, and the embedding comparison

`generalisation_ladder.ipynb`, over `scripts/generalisation_ladder.py`, asks two things with one experiment:
how far from the training data a cut-site predictor still works, and whether the 3Di fine-tuning is what
makes it work. One head recipe (the released FFN hyperparameters), three embedding arms, five splits, three
seeds, both raw and standardised features.

| arm | model | role |
|---|---|---|
| `esm3di` | the released adapter, as the shipped cutter uses | the embedding under test |
| `esmpp_small` | `Synthyra/ESMplusplus_small` at ESM3Di's own backbone revision, stock | isolates the 3Di fine-tuning |
| `esmpp_large` | `Synthyra/ESMplusplus_large`, stock, ~2x the parameters | is scale an alternative to fine-tuning? |

Splits hold out single sequences, single-linkage identity clusters at 90/70/50%, or whole genera. Single
linkage makes the separation exact: every training sequence is below the threshold to every test sequence.

```bash
sbatch  # or run directly on a GPU node
python scripts/generalisation_ladder.py --work-dir /scratch/$USER/cutter_ladder
jupyter nbconvert --to notebook --execute --inplace generalisation_ladder.ipynb
```

### How far the signal travels

The ESM3Di arm, site-level AP at ±2, over all 86 records. Raw features are the configuration the release
trains in (`run_comparison.py` defaults to `standardise=False`); standardised z-scores each dimension with
training-fold statistics.

| what the model has seen | site AP ±2, raw | site AP ±2, standardised | top-10 precision / recall ±2, raw |
|---|---|---|---|
| released heads, in-sample (not a generalisation estimate) | 0.76 | — | 0.67 / 0.72 |
| every other sequence, including near-identical relatives | 0.78 | 0.85 | 0.71 / 0.77 |
| nothing above 90% identity | 0.74 | 0.80 | 0.67 / 0.72 |
| nothing above 70% identity | 0.70 | 0.75 | 0.65 / 0.70 |
| nothing above 50% identity | 0.60 | 0.69 | 0.59 / 0.63 |
| nothing from the genus (as in the comparison above) | 0.18 | 0.19 | 0.26 / 0.28 |

So the gap between the released numbers and the leave-one-genus-out numbers is **not** mainly memorisation of
individual sequences. A head that has never seen the test sequence, nor any relative above 70% identity,
reaches 0.70 against 0.76 in-sample. What collapses performance is crossing the genus boundary, where no
homologue is detectable above the twilight zone. For a pipeline over *Amarillovirales* ORFs from the four
known genera, the 70-90% rows are the relevant expectation, not the leave-one-genus-out row.

Standardising the features is a free improvement the release does not take: +0.07 AP at leave-one-sequence-out
and +0.09 at the 50% split, at no inference cost, from z-scoring the head's inputs.

### Which embedding carries it

Against stock `ESMplusplus_small` — ESM3Di's own backbone at the same revision, same head, same folds, same
seeds. The answer depends on which metric is quoted, and that dependence is itself the result. Paired
differences, ESM3Di minus stock, mean over three seeds, tolerance ±2:

| split | residue AP, raw | residue AP, std. | site AP, raw | site AP, std. |
|---|---|---|---|---|
| leave-one-sequence-out | +0.039 | **+0.033** | +0.061 | +0.013 |
| leave-cluster-out 90% | +0.036 | **+0.026** | +0.056 | +0.004 |
| leave-cluster-out 70% | +0.039 | **+0.021** | +0.063 | +0.006 |
| leave-cluster-out 50% | +0.016 | **+0.018** | +0.024 | +0.012 |
| leave-one-genus-out | +0.012 | **+0.026** | −0.011 | +0.017 |

Residue AP scores the per-residue score profile. Site AP scores peaks after non-maximum suppression, matched
one-to-one to true sites. **On the profile, ESM3Di is ahead at every split under both preprocessings, and
standardising does not take it away. On the peaks, the raw-feature advantage collapses into seed noise once
the features are z-scored.**

The per-genus notebooks agree with the profile reading on an independent ranking metric. ROC AUC at
leave-one-genus-out, ESM3Di minus stock: +0.020 / +0.022 / +0.044 / +0.018 raw and +0.022 / +0.027 / +0.056 /
+0.064 standardised across *Hepacivirus*, *Orthoflavivirus*, *Pegivirus*, *Pestivirus* — ahead in all four
under both, and the gap *widens* with standardisation (+0.026 → +0.042), because z-scoring helps ESM3Di's
ranking (+0.018 mean AUC) far more than stock ESM++'s (+0.002).

Those notebooks are not the same training recipe, so compare the direction and not the absolute numbers. The
ladder uses the released bundle's `cutting_config.json` settings, so the arms are compared in the
configuration the shipped cutter ships in; `run_comparison.py` uses its own. Identical: head, dropout 0.45,
input dropout 0.10, lr 1e-3, batch 2048, AdamW, class-balanced BCE, the 86 records, the four genus folds,
1024-token windows with 128 overlap averaged. Different: 16 epochs against 12, weight decay 1e-4 against
3e-4, no OSCAR output-layer penalty against L1 1e-6 plus pairwise 2e-7, and three seeds against ten. Each
analysis is internally fair, since both arms are treated identically within each; the OSCAR term is the
difference most likely to act unevenly between arms, as it pushes the output layer towards grouping
correlated features and the two embeddings differ in dimension redundancy.

So the fine-tuning does put more cut-site signal into the embedding. What standardisation removes is the
advantage in *discrete peak calls*: it fixes stock ESM++'s localisation (+0.11 site AP per homologous split,
against ESM3Di's +0.05 to +0.09) while leaving its underlying ranking worse. The released head is an
unnormalised FFN, and badly scaled inputs cost it sharp peaks more than they cost it ranking. Practical
consequence: swapping the embedding buys a pipeline much less than the ranking metrics suggest, and the
remaining headroom at the operating point is in the head and the peak-picking step rather than the features.

The pre-specified structural reading — a gap that widens as homology is removed — is not supported, but
neither is its opposite. On standardised residue AP the advantage is flat across the whole ladder (+0.033 to
+0.018 to +0.026), a consistent small edge rather than a capability that switches on when homology runs out.
Cut sites are positional and partly motif-driven, so this task cannot separate "more virus-specific signal"
from "structural signal"; a direct test needs a structural target such as fold or domain-boundary recovery.

The `esmpp_large` arm was gated on ESM3Di beating stock ESM++ at matched parameter count. On the ranking
metrics it does, so the scaling question is still open; the job was cancelled before it started and no 600M
data exists here. It remains implemented behind `--arms esmpp_large`.

## Experiment

- **Embeddings:** ESM3Di as the published PEFT adapter from `cactuskid13/ESM3di_Small_MLM_3di`
  (subfolder `hf_compatible`), against stock `Synthyra/ESMplusplus_small` at revision
  `46c5f7d`. Both arms use identical 1024-residue windows with 128-residue overlap, averaged
  over the overlaps, which is what `ESM3DiPredictor` does; the adapter was fine-tuned at
  `max_seq_length: 1024`, and these polyproteins are 2,748–4,023 residues.
- **Labels and sequences:** the 86 ICTV records carrying parsed cleavage annotations — 287,411
  residues, 800 sites, a 0.278% positive rate. Cut positions follow the original rule
  (`FT SITE` annotated `/note="Cleavage"`, first residue of each range). Records without
  annotation are excluded rather than treated as all-negative.
- **Split:** leave one genus out across *Hepacivirus*, *Orthoflavivirus*, *Pegivirus* and
  *Pestivirus*, over whole sequences. Hyperparameters are fixed in advance; no held-out genus
  is used for model selection.
- **Head:** FFN 256→128, dropout 0.45/0.10 with 0.10 input dropout, AdamW lr 1e-3, weight
  decay 3e-4, batch 2048, 12 epochs, plus an OSCAR penalty on the final layer. Ten seeds per
  genus × arm, so 80 fits per run. The seed fixes head initialisation, dropout masks and
  batch order only.
- **Metrics:** ROC AUC, strict residue-level AP, AP after expanding labels by ±2 and ±5
  residues, and macro per-protein top-10 site recovery with non-maximum suppression and
  one-to-one matching within ±5 residues.

Read the tolerance-window APs against their own chance level: dilating by ±5 multiplies the
positives elevenfold, so chance AP rises from 0.003 to about 0.03. A higher AP ±5 than
strict AP is not evidence that predictions land within a few residues.

## Data audit

The parser now also reads single-residue `SITE` features, not only ranged ones, which raises the
count from 800 to 803 positive sites. Results generated before that fix contain 800 sites.

## Curated all-data retraining

`train_all_data.py` trains fresh FFN and Transformer heads from the current
ESM3Di checkpoint on the 86 ICTV records plus the two additional Pestivirus
entries with explicit `SITE /note="Cleavage"` annotations. This is a new,
curated 88-record baseline, not a reconstruction of the released 231-record
training set; the original training records and recipe are unavailable.

The other 35 additional Hepacivirus and Orthoflavivirus entries have no
explicit cleavage `SITE` annotation and are excluded rather than assigned
negative labels or inferred from `CHAIN` boundaries. The two added Pestivirus
sites are at residue 497; one has no evidence qualifier and one is supported
by sequence similarity (`ECO:0000250`). The training manifest records source
file hashes, per-sequence hashes, labels, exclusions, and model settings.
Training outputs go to a new directory and do not overwrite the released
heads.

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
  /home/dmoi/.venvs/esm3di-blackwell/bin/python \
  experiments/analyses/polyprotein_cut/train_all_data.py --dry-run

PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 \
  /home/dmoi/.venvs/esm3di-blackwell/bin/python \
  experiments/analyses/polyprotein_cut/train_all_data.py
```

By default, the retrained checkpoints and manifest are written to
`models/ictv_88_seed17/`. The command refuses to overwrite an existing output
directory; pass a new `--output-dir` to create another run.

## Running

Both notebooks run top to bottom and rebuild everything, including the embeddings; nothing
is read back from a previous run. A GPU is needed (~20 s per arm for the embeddings, then
about 1 s per fit). Large intermediates go to scratch: `oof_ffn_predictions.csv` is ~400 MB
and never enters the repository.

From the command line, the same two protocols are:

```bash
RUN=/scratch/$USER/cutsite_standardised
ADAPTER=$(python -c "from huggingface_hub import snapshot_download; from pathlib import Path
print(Path(snapshot_download(repo_id='cactuskid13/ESM3di_Small_MLM_3di',
      allow_patterns=['hf_compatible','hf_compatible/**']))/'hf_compatible')")

# Figure 2d
python scripts/run_comparison.py --adapter "$ADAPTER" --seeds 1,2,3,4,5,6,7,8,9,10 \
  --architectures ffn --epochs 12 --fast-loader --standardise \
  --cache-dir /scratch/$USER/cutsite_cache --output-dir "$RUN"

# the raw-feature sensitivity check: drop --standardise

python scripts/make_paper_figures.py \
  --results-dir results/esm3di_vs_esmpp_standardised \
  --predictions "$RUN"/oof_ffn_predictions.csv
```

Then copy `seed_metrics.csv`, `summary.csv` and `run_metadata.json` from `$RUN` into the
results directory; everything else there is a few kB.

### Options added for these runs

All default to the original behaviour, so an existing command line is unaffected.

| flag | effect |
|---|---|
| `--seeds`, `--architectures`, `--epochs` | as named |
| `--adapter` | build the ESM3Di arm from a Hugging Face PEFT adapter instead of a `.pt` checkpoint |
| `--standardise` | z-score features per dimension using training-fold statistics (ffn head only) |
| `--fast-loader` | keep the training fold on the GPU instead of streaming it through a `DataLoader`; about 25x faster and trains the same model, but the batch order comes from the device RNG, so runs are statistically equivalent rather than bit-identical |
| `--full-length-embeddings` | one forward pass per sequence instead of 1024-residue windows. Extrapolates well past the adapter's training length and is not reachable through the shipped API; a sensitivity check only |

`run_metadata.json` records which of these were used, along with the checkpoint hash, seed
list, device and metric definitions, so a results directory describes its own protocol.

### Fold divergence (Methods)

```bash
python scripts/cross_genus_identity.py
```

Aligns all 2,704 cross-genus pairs (Smith-Waterman, BLOSUM62). No pair exceeds ~32% identity
within its aligned region, and for every genus pair except the sister genera
*Hepacivirus*–*Pegivirus* the alignment covers under 7% of the shorter sequence — so a
held-out genus has no training-set homologue detectable above the twilight zone.

## Data audit

The original notebook evaluated 231 alignment rows, including repeated protein identifiers
and proteins with no parsed cleavage annotation, the latter converted to all-negative masks.
This comparison uses the 86 unique ICTV records with parsed labels instead, so its numbers
are not directly comparable with the historical notebook results.

A caution for anyone reusing `oof_ffn_predictions.csv`: `run_comparison.py` appends to it, so
an interrupted and resumed run can write a `(genus, arm, seed, sequence)` block twice.
Duplicates are not harmless — the pick-distance analysis works in per-sequence row-index
space, so a doubled sequence doubles every distance. `make_paper_figures.py` now drops
duplicates and prints a warning when it finds any.

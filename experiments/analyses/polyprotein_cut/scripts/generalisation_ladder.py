#!/usr/bin/env python3
"""Does ESM3Di carry per-residue signal that stock ESM++ does not, and how far does it travel?

One head recipe, one task, three embedding arms, five splits of increasing difficulty. The
splits answer how far from the training data a cut-site predictor still works; the arms answer
whether the 3Di fine-tuning is what makes it work, or whether a stock protein language model of
the same or twice the size does as well.

  arms      esm3di        the released PEFT adapter, i.e. the embeddings the shipped cutter uses
            esmpp_small   its own backbone, stock: isolates the effect of the 3Di fine-tuning
            esmpp_large   twice the parameters, stock: is scale an alternative to fine-tuning?

  splits    leave-one-sequence-out        near-identical relatives stay in training
            leave-cluster-out 90/70/50%   nothing above that identity remains
            leave-one-genus-out           nothing from the genus, as in run_comparison.py

Single linkage guarantees the separation: two sequences in different clusters are below the
threshold, so every training sequence is below it to every test sequence.

Both preprocessings are run, because the arms are not on a common scale and standardising can
help one more than the other: raw (what the shipped pipeline does) and standardised (z-scored
per dimension with training-fold statistics, as in run_comparison.py --standardise).

Results are appended as they are produced, so an interrupted run keeps what it finished.

Usage
-----
    python generalisation_ladder.py --work-dir /scratch/$USER/cutter_ladder
"""
from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from Bio import Align, SeqIO
from Bio.Align import substitution_matrices
from torch import nn

HERE = Path(__file__).resolve().parent.parent
DATA_DIR = HERE / "dataset" / "Amarillovirales"
RESULTS_DIR = HERE / "results" / "generalisation_ladder"
TOLERANCES = (0, 1, 2, 3, 5, 10)
NMS_RADIUS = 5
# The released bundle's ffn hyperparameters (cutting_config.json), used for every arm.
EPOCHS, LR, WEIGHT_DECAY, DROPOUT, INPUT_DROPOUT, BATCH = 16, 1e-3, 1e-4, 0.45, 0.1, 2048
IDENTITY_THRESHOLDS = (0.9, 0.7, 0.5)

CUTTER_REPO = "cactuskid13/ESM3di_Small_MLM_3di"
# ESM3Di's own backbone revision, so the stock small arm differs from it only by the adapter.
ESMPP_SMALL, ESMPP_SMALL_REVISION = "Synthyra/ESMplusplus_small", "46c5f7d"
# Pinned to the pre-"fastplms" remote code of 2026-06-17, the same day as the small pin above:
# later revisions import AttentionInterface, which needs transformers >= 4.50, while esm3di pins < 4.49.
ESMPP_LARGE, ESMPP_LARGE_REVISION = "Synthyra/ESMplusplus_large", "f813401"
ARMS = ("esm3di", "esmpp_small", "esmpp_large")


# --------------------------------------------------------------------------- data

def parse_cut_sites(path: Path) -> dict[str, list[int]]:
    """First residue of each FT SITE /note="Cleavage", as in run_comparison.py."""
    by_id: dict[str, set[int]] = {}
    current_id, pending_start, pending_cleavage = None, None, False

    def commit():
        nonlocal pending_start, pending_cleavage
        if current_id and pending_start is not None and pending_cleavage:
            by_id.setdefault(current_id, set()).add(pending_start)
        pending_start, pending_cleavage = None, False

    with path.open(encoding="utf-8", errors="replace") as handle:
        for raw in handle:
            line = raw.rstrip("\n")
            if line.startswith("ID"):
                commit()
                match = re.match(r"^ID\s+(\S+)", line)
                current_id = match.group(1) if match else None
            elif line.startswith("//"):
                commit()
                current_id = None
            elif current_id is not None:
                match = re.match(r"^FT\s+SITE\s+(\d+)(?:\.\.(\d+))?", line)
                if match:
                    commit()
                    pending_start = int(match.group(1))
                elif pending_start is not None and '/note="Cleavage"' in line:
                    pending_cleavage = True
                elif pending_start is not None and re.match(r"^FT\s{3}[A-Z]", line):
                    commit()
    commit()
    return {key: sorted(values) for key, values in by_id.items() if values}


def load_records() -> list[dict]:
    records, sites = [], {}
    for path in sorted(DATA_DIR.glob("*/hpraise*_ICTV")):
        sites.update(parse_cut_sites(path))
        for block in path.read_text(encoding="utf-8", errors="replace").split("//"):
            if block.strip():
                record = SeqIO.read(StringIO(block.strip() + "\n//"), "swiss")
                records.append({"identifier": record.name,
                                "genus": path.parent.name.removesuffix("-CHH"),
                                "sequence": str(record.seq).upper()})
    for record in records:
        record["sites"] = sites[record["identifier"]]
    if len(records) != 86:
        raise RuntimeError(f"expected 86 annotated ICTV records, found {len(records)}")
    return records


# ------------------------------------------------------------------- embeddings

def embeddings(arm: str, records: list[dict], work_dir: Path, device: str) -> list[np.ndarray]:
    """Per-residue embeddings, windowed identically for every arm."""
    cache = work_dir / f"embeddings_{arm}.npz"
    if cache.exists():
        store = np.load(cache)
        print(f"  cached embeddings: {cache}", flush=True)
        return [store[r["identifier"]] for r in records]

    from esm3di.inference.windowing import windowed_outputs

    sequences = [r["sequence"] for r in records]
    if arm == "esm3di":
        from esm3di.inference.cutting import embed_sequences, load_esm3di_embedding_model
        from esm3di.inference.cutting_bundle import resolve_bundle

        bundle = str(resolve_bundle(CUTTER_REPO, "cutter", None))
        model, tokenizer, is_t5 = load_esm3di_embedding_model(bundle, device)
        matrices = embed_sequences(model, tokenizer, sequences, is_t5, device)
    else:
        from transformers import AutoModel

        name, revision = ((ESMPP_SMALL, ESMPP_SMALL_REVISION) if arm == "esmpp_small"
                          else (ESMPP_LARGE, ESMPP_LARGE_REVISION))
        model = AutoModel.from_pretrained(name, revision=revision, trust_remote_code=True)
        tokenizer = model.tokenizer
        model = model.to(device).eval()

        def forward(input_ids, attention_mask):
            output = model(input_ids=input_ids, attention_mask=attention_mask,
                           output_hidden_states=True)
            if getattr(output, "hidden_states", None) is None:
                raise RuntimeError(f"{name} returned no hidden states")
            return output.hidden_states[-1]

        matrices = [m.numpy() for m in windowed_outputs(sequences, tokenizer, device, 8, forward)]

    for record, matrix in zip(records, matrices):
        if matrix.shape[0] != len(record["sequence"]):
            raise RuntimeError(f"{arm}: {record['identifier']} lost residues in embedding")
    np.savez(cache, **{r["identifier"]: m for r, m in zip(records, matrices)})
    del model
    torch.cuda.empty_cache()
    return matrices


# --------------------------------------------------------------------- identity

def _identity_pair(args):
    i, j, a, b = args
    aligner = Align.PairwiseAligner(mode="local",
                                    substitution_matrix=substitution_matrices.load("BLOSUM62"),
                                    open_gap_score=-11, extend_gap_score=-1)
    alignment = aligner.align(a, b)[0]
    matches = sum(1 for x, y in zip(alignment[0], alignment[1]) if x == y and x != "-")
    return i, j, matches / min(len(a), len(b))


def identity_matrix(records: list[dict], work_dir: Path) -> np.ndarray:
    cache = work_dir / "identity.npy"
    if cache.exists():
        return np.load(cache)
    alphabet = set(substitution_matrices.load("BLOSUM62").alphabet)
    clean = ["".join(c if c in alphabet else "X" for c in r["sequence"]) for r in records]
    pairs = [(i, j, clean[i], clean[j])
             for i in range(len(records)) for j in range(i + 1, len(records))]
    matrix = np.eye(len(records))
    with ProcessPoolExecutor() as pool:
        for i, j, value in pool.map(_identity_pair, pairs, chunksize=16):
            matrix[i, j] = matrix[j, i] = value
    np.save(cache, matrix)
    return matrix


def single_linkage(matrix: np.ndarray, threshold: float) -> np.ndarray:
    labels = np.arange(len(matrix))
    for i, j in zip(*np.where(np.triu(matrix >= threshold, 1))):
        labels[labels == labels[j]] = labels[i]
    return np.unique(labels, return_inverse=True)[1]


# ------------------------------------------------------------------------ model

class FFNHead(nn.Module):
    """The released head, plus the input dropout its training used."""

    def __init__(self, d_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(INPUT_DROPOUT),
            nn.Linear(d_in, 256), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_predict(features, labels, train_idx, test_idx, seed, device, standardise):
    torch.manual_seed(seed)
    x = torch.from_numpy(np.concatenate([features[i] for i in train_idx])).float().to(device)
    y = torch.from_numpy(np.concatenate([labels[i] for i in train_idx])).float().to(device)
    if standardise:
        mean, std = x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std

    model = FFNHead(x.shape[1]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=((len(y) - y.sum()) / y.sum()).detach())
    generator = torch.Generator(device=device).manual_seed(seed)

    model.train()
    for _ in range(EPOCHS):
        order = torch.randperm(len(y), device=device, generator=generator)
        for start in range(0, len(order), BATCH):
            batch = order[start:start + BATCH]
            optimiser.zero_grad()
            loss_fn(model(x[batch]), y[batch]).backward()
            optimiser.step()
    del x, y
    torch.cuda.empty_cache()

    model.eval()
    out = {}
    with torch.no_grad():
        for i in test_idx:
            test = torch.from_numpy(features[i]).float().to(device)
            if standardise:
                test = (test - mean) / std
            out[i] = torch.sigmoid(model(test)).cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------- scoring

def peaks(scores, radius=NMS_RADIUS, limit=None):
    taken = np.zeros(len(scores), bool)
    out = []
    for i in np.argsort(-scores, kind="stable"):
        if not taken[i]:
            out.append(int(i))
            taken[max(0, i - radius):i + radius + 1] = True
            if limit and len(out) >= limit:
                break
    return out


def average_precision(y, p):
    order = np.argsort(-p, kind="stable")
    y, p = np.asarray(y)[order], np.asarray(p)[order]
    last = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tps = np.cumsum(y)[last]
    precision, recall = tps / (last + 1), tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def dilate(y, k):
    if k == 0:
        return y
    out = np.zeros_like(y)
    for position in np.flatnonzero(y):
        out[max(0, position - k):position + k + 1] = 1
    return out


def match(calls, true_sites, k):
    free = {key: set(value) for key, value in true_sites.items()}
    flags = []
    for record, position, _ in sorted(calls, key=lambda c: -c[2]):
        near = [s for s in free[record] if abs(s - position) <= k]
        if near:
            free[record].remove(min(near, key=lambda s: (abs(s - position), s)))
            flags.append(True)
        else:
            flags.append(False)
    return np.array(flags, bool)


def label_vector(record):
    y = np.zeros(len(record["sequence"]), dtype=np.uint8)
    y[np.asarray(record["sites"]) - 1] = 1
    return y


def score(records, predictions, indices, k):
    indices = list(indices)
    y = np.concatenate([dilate(label_vector(records[i]), k) for i in indices])
    p = np.concatenate([predictions[i] for i in indices])
    true_sites = {i: set(np.asarray(records[i]["sites"]) - 1) for i in indices}
    n_sites = sum(len(records[i]["sites"]) for i in indices)

    calls = [(i, position, predictions[i][position])
             for i in indices for position in peaks(predictions[i])]
    flags = match(calls, true_sites, k)
    cumulative = np.cumsum(flags)
    precision = cumulative / np.arange(1, len(flags) + 1)
    recall = cumulative / n_sites
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=(precision + recall) > 0)
    best = int(np.argmax(f1))

    top10 = [(i, position, predictions[i][position])
             for i in indices for position in peaks(predictions[i], limit=10)]
    top10_flags = match(top10, true_sites, k)

    return {"tolerance": k, "n_sequences": len(indices), "n_sites": n_sites,
            "residue_ap": average_precision(y, p),
            "site_ap": float((precision * flags).sum() / n_sites),
            "tuned_precision": precision[best], "tuned_recall": recall[best], "tuned_f1": f1[best],
            "top10_precision": top10_flags.mean(), "top10_recall": top10_flags.sum() / n_sites}


def append(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


# ------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--preprocessing", default="raw,standardised")
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="write here instead of the default, e.g. to run an arm beside another job")
    parser.add_argument("--append", action="store_true",
                        help="keep existing result rows and add to them, e.g. when adding an arm later")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    arms = args.arms.split(",")
    preprocessings = args.preprocessing.split(",")

    records = load_records()
    labels = [label_vector(r) for r in records]
    print(f"{len(records)} records, {sum(len(r['sites']) for r in records)} sites", flush=True)

    matrix = identity_matrix(records, args.work_dir)
    nearest = (matrix - np.eye(len(matrix))).max(axis=1)
    print(f"identity to nearest other record: median {np.median(nearest):.2f}, "
          f"min {nearest.min():.2f}, max {nearest.max():.2f}", flush=True)

    splits = {"leave-one-sequence-out": [[i] for i in range(len(records))]}
    for threshold in IDENTITY_THRESHOLDS:
        clusters = single_linkage(matrix, threshold)
        splits[f"leave-cluster-out {int(threshold * 100)}%"] = [
            list(np.flatnonzero(clusters == c)) for c in np.unique(clusters)]
        print(f"identity {threshold:.0%}: {clusters.max() + 1} clusters", flush=True)
    splits["leave-one-genus-out"] = [
        [i for i, r in enumerate(records) if r["genus"] == g]
        for g in sorted({r["genus"] for r in records})]

    summary_path = results_dir / "ladder_seeds.csv"
    record_path = results_dir / "ladder_per_record.csv"
    if not args.append:
        for path in (summary_path, record_path):
            path.unlink(missing_ok=True)

    # raw first, so an interrupted run still covers every arm under the shipped preprocessing
    for preprocessing in preprocessings:
        for arm in arms:
            print(f"=== {arm}, {preprocessing}", flush=True)
            features = embeddings(arm, records, args.work_dir, args.device)
            print(f"  d={features[0].shape[1]}", flush=True)
            for name, folds in splits.items():
                for seed in seeds:
                    predictions = {}
                    for test_idx in folds:
                        train_idx = [i for i in range(len(records)) if i not in set(test_idx)]
                        predictions.update(train_predict(
                            features, labels, train_idx, test_idx, seed, args.device,
                            preprocessing == "standardised"))
                    common = {"arm": arm, "preprocessing": preprocessing, "split": name, "seed": seed}
                    append(summary_path, [
                        {**common, **score(records, predictions, range(len(records)), k)}
                        for k in TOLERANCES])
                    append(record_path, [
                        {**common, "identifier": records[i]["identifier"],
                         "genus": records[i]["genus"], "nearest_identity": nearest[i],
                         "sites": len(records[i]["sites"]),
                         **{key: value for key, value in score(records, predictions, [i], k).items()
                            if key in ("tolerance", "top10_recall", "top10_precision", "site_ap")}}
                        for k in TOLERANCES for i in range(len(records))])
                    print(f"  {name} seed {seed} done", flush=True)
            del features

    summary = pd.read_csv(summary_path)
    summary.drop(columns="seed").groupby(
        ["arm", "preprocessing", "split", "tolerance"]).mean().to_csv(results_dir / "ladder.csv")
    (results_dir / "ladder_metadata.json").write_text(json.dumps(
        {"seeds": seeds, "arms": sorted(summary["arm"].unique()),
         "preprocessings": sorted(summary["preprocessing"].unique()),
         "epochs": EPOCHS, "lr": LR, "weight_decay": WEIGHT_DECAY, "dropout": DROPOUT,
         "input_dropout": INPUT_DROPOUT, "batch": BATCH, "head": "ffn, released hyperparameters",
         "models": {"esm3di": CUTTER_REPO,
                    "esmpp_small": f"{ESMPP_SMALL}@{ESMPP_SMALL_REVISION}",
                    "esmpp_large": f"{ESMPP_LARGE}@{ESMPP_LARGE_REVISION}"},
         "splits": {name: len(folds) for name, folds in splits.items()},
         "identity": "Smith-Waterman BLOSUM62, matches / shorter sequence, single linkage"},
        indent=2) + "\n")
    print("written to", results_dir, flush=True)


if __name__ == "__main__":
    main()

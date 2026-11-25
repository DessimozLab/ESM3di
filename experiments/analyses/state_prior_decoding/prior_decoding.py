"""Decoding ESM3Di 3Di states with a correction for the training state frequencies.

The released model outputs, for every residue, a probability over the 20 3Di states and takes the most
likely one. A classifier trained with cross-entropy learns the posterior p(state | sequence), which
includes the prior p(state) of the training labels, so frequent states win whenever the model is unsure.
Prior-corrected decoding takes

    argmax_s  log p(s | sequence) - tau * log prior(s)

tau = 0 is the released decoding; tau = 1 divides the prior out completely (the decision a model trained on
uniformly distributed states would make).

The probabilities do not depend on tau, so they are computed once per dataset (`cache_probabilities`)
and every tau is decoded from the cache (`decode`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

STATES = "ACDEFGHIKLMNPQRSTVWY"   # the model's label order (esm3di.inference.predictor.VOCAB_3DI)
PRIOR_FILE = Path(__file__).resolve().parents[3] / "benchmarks" / "quality" / "bfvd_3di_freq_matrix.tsv"


def read_fasta(path):
    """[(header, sequence)], header up to the first whitespace, sequence upper case."""
    records, name, parts = [], None, []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(parts)))
            name, parts = line[1:].split()[0], []
        elif line.strip():
            parts.append(line.strip().upper())
    return records + ([(name, "".join(parts))] if name is not None else [])


def write_fasta(records, path):
    Path(path).write_text("".join(f">{name}\n{sequence}\n" for name, sequence in records))


def log_prior(path=PRIOR_FILE):
    """Natural log of the BFVD training-label state frequencies, in STATES order."""
    counts = {}
    for line in Path(path).read_text().splitlines():
        state, count = line.split("\t")
        if state != "TOTAL":
            counts[state] = int(count)
    assert set(counts) == set(STATES), sorted(counts)
    frequencies = np.array([counts[s] for s in STATES], float)
    return np.log(frequencies / frequencies.sum())


def cache_probabilities(records, output, model=None, batch_size=16, device=None):
    """Per-residue state probabilities of every record, saved as one float16 array plus offsets.

    Uses the released predictor (Hugging Face weights, window averaging as in `esm3di-infer predict`).
    Records are processed sorted by length, for batching, and stored in input order.
    """
    output = Path(output)
    if output.exists():
        return load_probabilities(output)
    from esm3di.inference.predictor import DEFAULT_HF_REPO, ESM3DiPredictor

    predictor = ESM3DiPredictor(model or DEFAULT_HF_REPO, device=device)
    assert "".join(predictor.label_vocab) == STATES, predictor.label_vocab
    order = sorted(range(len(records)), key=lambda i: len(records[i][1]))
    probabilities = [None] * len(records)
    for index, probs in zip(order, predictor._probabilities([records[i][1] for i in order], batch_size)):
        probabilities[index] = probs.numpy().astype(np.float16)
    lengths = np.array([len(p) for p in probabilities])
    assert all(len(p) == len(seq) for p, (_, seq) in zip(probabilities, records))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, names=np.array([name for name, _ in records]), lengths=lengths,
             probabilities=np.concatenate(probabilities))
    return load_probabilities(output)


def load_probabilities(path):
    """{name: (length, 20) float32 array} from a `cache_probabilities` file, in stored order."""
    data = np.load(path)
    ends = np.cumsum(data["lengths"])
    flat = data["probabilities"].astype(np.float32)
    return {str(name): flat[end - length:end]
            for name, length, end in zip(data["names"], data["lengths"], ends)}


def decode(probabilities, tau, prior=None):
    """{name: 3Di string} decoded from cached probabilities with prior correction `tau`."""
    prior = log_prior() if prior is None else prior
    letters = np.array(list(STATES))
    with np.errstate(divide="ignore"):
        return {name: "".join(letters[(np.log(p) - tau * prior).argmax(axis=1)])
                for name, p in probabilities.items()}


def entropy_bits(sequences):
    """Shannon entropy (bits) of the pooled state frequencies of an iterable of 3Di strings."""
    joined = "".join(sequences)
    counts = np.array([joined.count(s) for s in STATES], float)
    shares = counts[counts > 0] / counts.sum()
    return float(-(shares * np.log2(shares)).sum())


def identity(predicted, reference):
    """(macro, micro) positional identity of matched 3Di strings, over the names of `reference`."""
    correct = total = 0
    per_protein = []
    for name, ref in reference.items():
        pred = predicted[name]
        assert len(pred) == len(ref), name
        matches = sum(a == b for a, b in zip(pred, ref))
        per_protein.append(matches / len(ref))
        correct += matches
        total += len(ref)
    return float(np.mean(per_protein)), correct / total


def read_foldseek_ss(prefix):
    """{name: 3Di string} from a Foldseek database (`prefix`_ss with `prefix`.lookup)."""
    prefix = str(prefix)
    names = dict(line.split("\t")[:2] for line in open(f"{prefix}.lookup"))
    data = Path(f"{prefix}_ss").read_bytes()
    result = {}
    for line in open(f"{prefix}_ss.index"):
        key, offset, length = line.split()[:3]
        result[names[key]] = data[int(offset):int(offset) + int(length)].rstrip(b"\x00\n").decode().upper()
    return result

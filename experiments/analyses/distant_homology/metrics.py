"""Scoring for the unified distant-homologue benchmark.

Self-contained: numpy and pandas only.

Definitions, identical for every family and kept the same as the original per-family notebooks so the
numbers remain comparable:

  distant homologue   same protein class, different group (genus, or viral group for the Flaviviridae).
                      Purely taxonomic: NO identity threshold is applied, so a cross-genus pair that happens
                      to be 60% identical is still a positive. "Distant" describes where the pairs sit on
                      average, not a filter that was imposed. The identity each pair actually has is reported
                      alongside, and is what identity_spread and by_identity bin on.
  negative            a pair of different protein classes within the same family
  identity            Foldseek's fident, the fraction of identical amino acids over the columns of the
                      alignment, taken from ONE common alignment -- the structure-derived (ColabFold) one --
                      so that every method is binned identically. Local, not global: the denominator is the
                      aligned length, not the protein length. Structure-guided alignments span whole domains
                      including divergent regions, so they report lower identity than a sequence-only
                      alignment of the same pair.
  pair score          the hit of the alphabetically first sequence against the second, falling back to the
                      reverse. NOT the better of the two directions: best-of-both is never worse and would
                      inflate every figure (mean +0.007 when this was measured).

Three metrics per protein class, because they disagree and each answers a different question:

  sensitivity to 1st FP   how far down a query's ranking you get before the first wrong-class hit. The field
                          standard for structural search, but one early error zeroes a query, and it is not
                          scale-invariant, so it is only comparable within a fixed database.
  ROC AUC                 whether the ordering as a whole is right, ignoring where the errors fall.
  AUPRC                   average precision. Negatives outnumber positives heavily per protein class here
                          (roughly 10:1 to 40:1), which is the regime where ROC AUC flatters a method, so
                          this is the more honest of the two.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALN_COLUMNS = ["query", "target", "fident", "alnlen", "qstart", "qend",
               "tstart", "tend", "qlen", "tlen", "evalue", "bits"]
DETECTION_EVALUE = 1e-3
PERMISSIVE_EVALUE = 10.0


def pair_matrix(tsv, ids, column="evalue"):
    """Upper-triangle pair scores, forward-preferred, plus the same for amino-acid identity."""
    pos = {x: i for i, x in enumerate(ids)}
    n = len(ids)
    t = pd.read_table(tsv, header=None, names=ALN_COLUMNS, dtype={"query": str, "target": str})
    t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
    qi = t["query"].map(pos).to_numpy().astype(int)
    ti = t["target"].map(pos).to_numpy().astype(int)
    E = np.full((n, n), np.inf)
    F = np.zeros((n, n))
    seen = np.zeros((n, n), bool)
    E[qi, ti] = t[column].to_numpy()
    F[qi, ti] = t["fident"].to_numpy()
    seen[qi, ti] = True
    iu = np.triu_indices(n, 1)
    forward = seen[iu]
    return (np.where(forward, E[iu], E.T[iu]),
            np.where(forward, F[iu], F.T[iu]))


def masks(protein, group):
    """distant-homologue and negative masks over the upper triangle."""
    n = len(protein)
    iu = np.triu_indices(n, 1)
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (group[:, None] == group[None, :])[iu]
    return same_p & ~same_g, ~same_p


def roc_auc(score, positive, mask):
    """Mann-Whitney AUC with ties at half, higher score = more likely positive."""
    s, p = score[mask], positive[mask]
    if p.sum() == 0 or (~p).sum() == 0:
        return np.nan
    u, r = np.unique(s, return_inverse=True)
    npos = np.bincount(r, weights=p, minlength=len(u))
    nneg = np.bincount(r, weights=~p, minlength=len(u))
    below = np.cumsum(nneg) - nneg
    return float((npos * (below + nneg / 2)).sum() / (npos.sum() * nneg.sum()))


def average_precision(score, positive, mask):
    """Area under precision-recall, computed by stepping down the ranking; ties share their average rank."""
    s, p = score[mask], positive[mask]
    if p.sum() == 0:
        return np.nan
    order = np.argsort(-s, kind="mergesort")
    p = p[order]
    tp = np.cumsum(p)
    precision = tp / np.arange(1, len(p) + 1)
    return float((precision * p).sum() / p.sum())


def sensitivity_to_first_fp(E, protein, group):
    """Per query: the share of its distant homologues ranked above its first different-class hit."""
    n = len(protein)
    iu = np.triu_indices(n, 1)
    S = np.full((n, n), np.inf)
    S[iu] = E
    S.T[iu] = E
    distant = (protein[:, None] == protein[None, :]) & (group[:, None] != group[None, :])
    other = protein[:, None] != protein[None, :]
    out = np.full(n, np.nan)
    for i in range(n):
        if distant[i].any() and other[i].any():
            out[i] = np.mean(S[i, distant[i]] < S[i, other[i]].min())
    return out


def evaluate(tsv, d, bootstraps=200, seed=0):
    """All metrics for one method on one family: overall, and per protein class."""
    ids = list(d["id"])
    protein = d["protein"].to_numpy()
    group = d["group"].to_numpy()
    E, F = pair_matrix(tsv, ids)
    distant, other = masks(protein, group)
    score = -E                                     # lower E-value = more likely a homologue
    sens = sensitivity_to_first_fp(E, protein, group)

    rng = np.random.default_rng(seed)
    n = len(ids)
    iu = np.triu_indices(n, 1)
    boots = []
    for _ in range(bootstraps):
        c = rng.multinomial(n, np.full(n, 1 / n))
        w = (c[iu[0]] * c[iu[1]]).astype(float)
        m = (distant | other) & (w > 0)
        if m.sum():
            boots.append(roc_auc(score, distant, m))
    overall = {"proteins": n, "distant pairs": int(distant.sum()), "negative pairs": int(other.sum()),
               "ROC AUC": roc_auc(score, distant, distant | other),
               "AUC CI low": float(np.nanpercentile(boots, 2.5)) if boots else np.nan,
               "AUC CI high": float(np.nanpercentile(boots, 97.5)) if boots else np.nan,
               "AUPRC": average_precision(score, distant, distant | other),
               "sensitivity to 1st FP": float(np.nanmean(sens)),
               "detected at E<1e-3 (%)": 100 * float(np.mean(E[distant] < DETECTION_EVALUE)),
               "negatives at E<1e-3": int((E[other] < DETECTION_EVALUE).sum())}

    rows = []
    for p_ in sorted(set(protein)):
        in_p = distant & (protein[iu[0]] == p_)
        if not in_p.any():
            continue
        m = in_p | other
        ident = 100 * F[in_p]
        rows.append({"protein": p_, "proteins": int((protein == p_).sum()), "distant pairs": int(in_p.sum()),
                     "ROC AUC": roc_auc(score, in_p, m),
                     "AUPRC": average_precision(score, in_p, m),
                     "sensitivity to 1st FP": float(np.nanmean(sens[protein == p_])),
                     "detected at E<1e-3 (%)": 100 * float(np.mean(E[in_p] < DETECTION_EVALUE)),
                     "median identity (%)": float(np.median(ident)) if len(ident) else np.nan,
                     "negatives:positives": float(other.sum() / in_p.sum())})
    return overall, pd.DataFrame(rows)


def reference_identity(tsv, d):
    """Amino-acid identity per pair, from one common alignment (the structure-derived one).

    Every method must be binned by the SAME identity estimate. Binning each method by its own alignment is
    wrong and visibly so: a method that barely detects a pair reports a short, high-identity alignment, which
    pushes its failures into the high-identity bins and makes detection appear to fall as identity rises.
    """
    _, F = pair_matrix(tsv, list(d["id"]))
    return 100 * F


def by_identity(tsv, d, ident_ref, edges=(0, 20, 25, 30, 40, 101)):
    """Per identity bin: how many distant pairs fall in it, and how well each is recovered.

    Positives are the distant pairs whose reference identity falls in the bin; the negatives are always the
    family's full set of different-class pairs, unbinned, because a negative pair has no meaningful identity
    to bin by. Three complementary numbers:

      detected at E<1e-3 (%)   the operational answer: would a user running a default search see this pair.
                               Depends on Foldseek's E-value calibration as well as on the alignment score.
      detected at E<10 (%)     the same count under a permissive threshold. The distance between the two
                               columns is what strict calibration costs; a method whose signal is present but
                               poorly calibrated shows a large spread here.
      ROC AUC                  threshold-free: are the bin's distant pairs ranked above the negatives. Unlike
                               AUPRC this is invariant to how many pairs land in the bin, so it is the only
                               one of the three that is comparable from one bin to the next.
    """
    ids = list(d["id"])
    protein, group = d["protein"].to_numpy(), d["group"].to_numpy()
    E, _ = pair_matrix(tsv, ids)
    distant, other = masks(protein, group)
    score = -E
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = distant & (ident_ref >= lo) & (ident_ref < hi)
        if not in_bin.any():
            continue
        ev = E[in_bin]
        rows.append({"identity bin": f"{lo}-{hi}%", "pairs": int(in_bin.sum()),
                     "detected at E<1e-3 (%)": 100 * float(np.mean(ev < DETECTION_EVALUE)),
                     "detected at E<10 (%)": 100 * float(np.mean(ev < PERMISSIVE_EVALUE)),
                     "ROC AUC": roc_auc(score, in_bin, in_bin | other)})
    return pd.DataFrame(rows)


def identity_spread(tsv, d):
    """How far apart the distant pairs of one family actually sit, by reference identity."""
    _, F = pair_matrix(tsv, list(d["id"]))
    distant, _ = masks(d["protein"].to_numpy(), d["group"].to_numpy())
    f = 100 * F[distant]
    return {"5th pct identity (%)": float(np.percentile(f, 5)),
            "median identity (%)": float(np.median(f)),
            "95th pct identity (%)": float(np.percentile(f, 95)),
            "pairs below 25% identity": 100 * float(np.mean(f < 25)),
            "pairs at or above 40% identity": 100 * float(np.mean(f >= 40))}

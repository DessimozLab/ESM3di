"""Does Foldseek iterative profile search help distant-homologue detection with predicted 3Di?

Flaviviridae E/E1/E2 glycoproteins (626), all-vs-all `foldseek search --num-iterations N --alignment-type 2
-e inf` for 3Di from AlphaFold2 structures, ESM3Di and ProstT5, scored as in
`phylogeny/flaviviridae/flaviviridae_group_auc.ipynb` (distant homologues = same protein, other group;
negatives = pairs of different proteins).

Notes on Foldseek 10 iterative search: it always uses the k-mer prefilter (`--exhaustive-search` is ignored;
here 99.2% of all pairs pass it); round 1 keeps hits with E < 1e-3, which build the profile
(`--e-profile 1e-3`), and later rounds add only pairs not found before, scored against the profile. One
iteration is run with the same prefilter as a like-for-like baseline, next to the exhaustive search of the
original benchmark.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "state_prior_decoding"))
from evaluate_searches import (COLUMNS, FOLDSEEK, GLYCO_INPUTS, THREADS, auc, glyco_pairs,  # noqa: E402
                               sensitivity_to_first_fp)
from monophyly import glycoprotein_labels  # noqa: E402  (path added by evaluate_searches)

WORK = Path("/scratch/fweikert/profile_search")
DATABASES = {
    "AlphaFold2": Path("/scratch/fweikert/data/bfvd_overlap/3di/af2"),
    "ESM3Di": Path("/scratch/fweikert/state_prior_decoding/glyco_tau0.0/db"),
    "ProstT5": Path("/scratch/fweikert/phylogeny/flaviviridae/prostt5_fullglyco/db"),
}
ITERATIONS = [1, 2, 3]


def search(db, iterations, out_dir, exhaustive=False):
    output = out_dir / "allvall.tsv"
    if not output.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        extra = ["--exhaustive-search", 1] if exhaustive else ["--num-iterations", iterations]
        for args in (["search", db, db, out_dir / "res", out_dir / "tmp", "--alignment-type", 2, "-e", "inf",
                      "--threads", THREADS, *extra],
                     ["convertalis", db, db, out_dir / "res", output, "--format-output", ",".join(COLUMNS)]):
            subprocess.run([FOLDSEEK, *map(str, args)], check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
    return pd.read_table(output, header=None, names=COLUMNS)


def main():
    labels = glycoprotein_labels({p: GLYCO_INPUTS / f"refolded_fullglyco_{p}_aa.fas" for p in ("E", "E1", "E2")})
    group = {tip: label[:6] for tip, label in labels.items() if label[4:6] != "UN"}
    rows = []
    for method, db in DATABASES.items():
        runs = [("exhaustive", 1, True)] + [(f"{n} iteration{'s' * (n > 1)}", n, False) for n in ITERATIONS]
        for setting, n, exhaustive in runs:
            pairs = glyco_pairs(search(db, n, WORK / method / setting.replace(" ", "_"), exhaustive), group)
            distant = (pairs["same_protein"] & ~pairs["same"]).to_numpy()
            keep = ~pairs["same"].to_numpy()
            other = ~pairs["same_protein"].to_numpy()
            rows.append({
                "method": method, "search": setting,
                "distant homologues AUC (E-value)": auc(distant[keep], -pairs["evalue"].to_numpy()[keep]),
                "sensitivity to 1st FP": sensitivity_to_first_fp(pairs, group),
                "distant pairs E<1e-3": int((pairs["evalue"].to_numpy()[distant] < 1e-3).sum()),
                "distant pairs total": int(distant.sum()),
                "other-protein pairs E<1e-3": int((pairs["evalue"].to_numpy()[other] < 1e-3).sum()),
            })
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    (HERE / "results").mkdir(exist_ok=True)
    table.to_csv(HERE / "results" / "flaviviridae_profile_search.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

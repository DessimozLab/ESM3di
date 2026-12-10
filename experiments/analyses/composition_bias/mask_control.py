"""Control for step 3: mask the same NUMBER of residues in the same block-length distribution, but at
random positions instead of at the low-complexity runs. Separates 'coil runs are load-bearing' from
'any 34% masking costs this much'."""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
exec(open("mask_and_rescore.py").read().split("# --- run ---")[0])   # reuse masks, scoring, constants

RNG = np.random.default_rng(0)

def run_blocks(s, minlen):
    """(start, length) of every run of >= minlen identical states."""
    a = np.frombuffer(s.encode(), np.uint8)
    same = np.concatenate(([False], a[1:] == a[:-1]))
    starts = np.flatnonzero(np.concatenate(([True], ~same)))
    ends = np.append(starts[1:], len(a))
    return [(int(st), int(en - st)) for st, en in zip(starts, ends) if en - st >= minlen]

def mask_random_blocks(s, minlen=5):
    """Same block lengths, random positions."""
    blocks = run_blocks(s, minlen)
    if not blocks:
        return s
    a = np.frombuffer(s.encode(), np.uint8).copy()
    n = len(a)
    for _, L in blocks:
        if L >= n:
            a[:] = ord("X"); break
        st = int(RNG.integers(0, n - L + 1))
        a[st:st + L] = ord("X")
    return a.tobytes().decode()

FAM = families()
rows, prows = [], []
for family, tag in TAGS.items():
    protein_map, group_map, _, _, _ = FAM[family]
    threedi = {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss(ESM[tag]).items()}
    aa = {}
    for p in AA[tag]:
        aa.update({k.split()[0].removesuffix(".pdb"): v for k, v in read_fasta(p)})
    ids = sorted(k for k in threedi if k in protein_map and k in aa and len(aa[k]) == len(threedi[k]))
    protein = np.array([protein_map[k] for k in ids]); group = np.array([group_map[k] for k in ids])
    masked = {k: mask_random_blocks(threedi[k]) for k in ids}
    frac = float(np.mean([sum(c == "X" for c in masked[k]) / len(masked[k]) for k in ids]))
    db, tsv = WORK / f"{tag}_randblocks", WORK / f"{tag}_randblocks.tsv"
    if not tsv.exists():
        write_foldseek_db([(k, aa[k]) for k in ids], [(k, masked[k]) for k in ids], str(db))
        subprocess.run([FOLDSEEK, "easy-search", str(db), str(db), str(tsv), str(WORK / f"tmp_rb_{tag}")]
                       + SEARCH, check=True, capture_output=True)
    main, per_p = score_search(tsv, ids, protein, group)
    main.update({"family": family, "variant": "mask random blocks (matched sizes)",
                 "masked residue fraction": frac})
    rows.append(main)
    for p_, v in per_p.items():
        prows.append({"family": family, "variant": "mask random blocks (matched sizes)", "protein": p_,
                      "sensitivity to 1st FP": v})
    print(f"{family:16s} masked {frac:5.1%}  AUC {main['distant AUC']:.3f}  "
          f"sens {main['sensitivity to 1st FP']:.3f}  FP {main['other-protein pairs E<1e-3']:4d}", flush=True)

pd.concat([pd.read_csv("masking_summary.csv"), pd.DataFrame(rows)]).to_csv("masking_summary.csv", index=False)
pd.concat([pd.read_csv("masking_per_protein.csv"), pd.DataFrame(prows)]).to_csv("masking_per_protein.csv", index=False)
print("written")

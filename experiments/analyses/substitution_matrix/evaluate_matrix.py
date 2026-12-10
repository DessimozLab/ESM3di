"""Search with the refitted 3Di substitution matrices and score exactly as the benchmarks do.

Arms: the stock Foldseek matrix passed explicitly (plumbing check, must reproduce the default), the
leave-one-family-out ESM3Di refit (the honest number), and the pooled refit (leaky upper bound).
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSES = HERE.parent
sys.path.insert(0, str(ANALYSES / "composition_bias"))
exec(open(ANALYSES / "composition_bias/mask_and_rescore.py").read().split("# --- run ---")[0])

MATDIR = HERE / "matrices"
STOCK = ANALYSES / "searchability/mat3di.out"
WORK = Path("/scratch/fweikert/submat"); WORK.mkdir(exist_ok=True)
ARMS = {"default (no --sub-mat)": None,
        "stock mat3di via --sub-mat": STOCK,
        "ESM3Di refit, leave-one-family-out": "heldout",
        "ESM3Di refit, pooled (leaky)": MATDIR / "refit_esm3di_pooled.out"}


def bg_recovery(tsv, ids, protein, group, q=99.9):
    """Calibration-free: threshold on each arm's own non-homologous background, then recall."""
    n = len(ids); pos = {x: i for i, x in enumerate(ids)}
    t = pd.read_table(tsv, header=None, names=COLUMNS, dtype={"query": str, "target": str})
    for c in ("query", "target"):
        t[c] = t[c].str.removesuffix(".pdb")
    t = t[t["query"].isin(pos) & t["target"].isin(pos) & (t["query"] != t["target"])]
    B = np.zeros((n, n))
    B[t["query"].map(pos).to_numpy().astype(int), t["target"].map(pos).to_numpy().astype(int)] = t["bits"].to_numpy()
    iu = np.triu_indices(n, 1)
    same_p = (protein[:, None] == protein[None, :])[iu]
    same_g = (group[:, None] == group[None, :])[iu]
    pair = np.maximum(B[iu], B.T[iu])
    bg, tp = pair[~same_p], pair[same_p & ~same_g]
    thr = np.percentile(bg, q)
    return float(thr), 100 * float((tp > thr).mean())


def main():
    FAM = families()
    rows = []
    for family, tag in TAGS.items():
        protein_map, group_map, _, _, _ = FAM[family]
        threedi = {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss(ESM[tag]).items()}
        aa = {}
        for p in AA[tag]:
            aa.update({k.split()[0].removesuffix(".pdb"): v for k, v in read_fasta(p)})
        ids = sorted(k for k in threedi if k in protein_map and k in aa and len(aa[k]) == len(threedi[k]))
        protein = np.array([protein_map[k] for k in ids]); group = np.array([group_map[k] for k in ids])
        db = WORK / f"{tag}_db"
        if not Path(str(db) + ".dbtype").exists():
            write_foldseek_db([(k, aa[k]) for k in ids], [(k, threedi[k]) for k in ids], str(db))
        print(f"\n{family}: {len(ids)} proteins", flush=True)

        for arm, mat in ARMS.items():
            if mat == "heldout":
                mat = MATDIR / f"refit_esm3di_heldout_{tag}.out"
            slug = arm.split(" (")[0].replace(" ", "_").replace(",", "").replace("--", "")
            tsv = WORK / f"{tag}_{slug}.tsv"
            if not tsv.exists():
                cmd = [FOLDSEEK, "easy-search", str(db), str(db), str(tsv), str(WORK / f"tmp_{slug}_{tag}")] + SEARCH
                if mat is not None:
                    cmd += ["--sub-mat", f"aa:{mat},nucl:{mat}"]
                subprocess.run(cmd, check=True, capture_output=True)
            main_t, per_p = score_search(tsv, ids, protein, group)
            thr, rec = bg_recovery(tsv, ids, protein, group)
            main_t.update({"family": family, "arm": arm, "bitscore threshold (99.9 pct bg)": thr,
                           "recovered at matched bg (%)": rec})
            rows.append(main_t)
            print(f"  {arm:38s} AUC {main_t['distant AUC']:.3f}  sens {main_t['sensitivity to 1st FP']:.3f}  "
                  f"FP {main_t['other-protein pairs E<1e-3']:4d}  bg-thr {thr:6.0f}  recovered {rec:5.1f}%",
                  flush=True)
            for p_, v in per_p.items():
                rows.append({"family": family, "arm": arm, "protein": p_, "sensitivity to 1st FP": v})
    pd.DataFrame(rows).to_csv(HERE / "results/matrix_search.csv", index=False)
    print("\nwritten")


if __name__ == "__main__":
    main()

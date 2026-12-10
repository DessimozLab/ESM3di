"""Close the loophole in the matrix refit: the refitted matrix has a different scale from Foldseek's, so the
default gap penalties (open 10, extend 1) are relatively cheaper against it. Sweep gap-open for BOTH the stock
and the refitted matrix; the stock arm is the control that separates a penalty effect from a matrix effect.
"""
import subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ANALYSES = HERE.parent
exec(open(ANALYSES / "composition_bias/mask_and_rescore.py").read().split("# --- run ---")[0])

STOCK = ANALYSES / "searchability/mat3di.out"
WORK = Path("/scratch/fweikert/submat"); WORK.mkdir(exist_ok=True)
GAP_OPENS = [10, 12, 14, 16]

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
    print(f"\n{family}", flush=True)
    for mname, mat in (("stock mat3di", STOCK),
                       ("ESM3Di refit (LOFO)", HERE / f"matrices/refit_esm3di_heldout_{tag}.out")):
        for go in GAP_OPENS:
            slug = f"{mname.split()[0]}_go{go}"
            tsv = WORK / f"{tag}_gap_{slug}.tsv"
            if not tsv.exists():
                subprocess.run([FOLDSEEK, "easy-search", str(db), str(db), str(tsv),
                                str(WORK / f"tmpgap_{slug}_{tag}")] + SEARCH
                               + ["--sub-mat", f"aa:{mat},nucl:{mat}",
                                  "--gap-open", f"aa:{go},nucl:{go}"],
                               check=True, capture_output=True)
            main_t, per_p = score_search(tsv, ids, protein, group)
            gapset = [v for p_, v in per_p.items()
                      if (family, p_) in {("Flaviviridae", "E0"), ("Flaviviridae", "E1"),
                                          ("Flaviviridae", "E2"), ("Rhabdoviridae", "M"),
                                          ("Rhabdoviridae", "P")}]
            main_t.update({"family": family, "matrix": mname, "gap open": go,
                           "gap-set mean sensitivity": float(np.mean(gapset)) if gapset else np.nan})
            rows.append(main_t)
            print(f"  {mname:22s} gap-open {go:2d}  AUC {main_t['distant AUC']:.3f}  "
                  f"sens {main_t['sensitivity to 1st FP']:.3f}  FP {main_t['other-protein pairs E<1e-3']:4d}"
                  + (f"  gap-set {main_t['gap-set mean sensitivity']:.3f}" if gapset else ""), flush=True)
            pd.DataFrame(rows).to_csv(HERE / "results/gap_penalty_sweep.csv", index=False)
print("\ndone")

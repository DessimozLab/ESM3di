"""Does the output entropy deficit predict the search gap? Tests the argument that ESM3Di's compressed
alphabet usage is the cause of its distant-homologue deficit, and therefore that a model whose output is
distributed more like real 3Di would close it."""
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
# gap (structure-3Di sensitivity minus ESM3Di) and alignment recovery, from ../searchability/README.md
GAP = {("Picornaviridae", "2C"): 0.000, ("Picornaviridae", "3C"): 0.000, ("Picornaviridae", "3D"): 0.000,
       ("Picornaviridae", "VP1"): 0.000, ("Rhabdoviridae", "N"): 0.002, ("Rhabdoviridae", "G"): 0.004,
       ("Picornaviridae", "2B"): 0.008, ("Picornaviridae", "3A"): 0.048, ("Flaviviridae", "E0"): 0.190,
       ("Flaviviridae", "E1"): 0.306, ("Rhabdoviridae", "M"): 0.422, ("Rhabdoviridae", "P"): 0.597,
       ("Flaviviridae", "E2"): 0.714}
RECOVERY = {"2C": 0.793, "3C": 0.767, "3D": 0.893, "VP1": 0.611, "N": 0.534, "G": 0.352, "2B": 0.383,
            "3A": 0.469, "E0": 0.282, "E1": 0.352, "M": 0.272, "P": 0.143, "E2": 0.178}

spearman = lambda a, b: float(np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1])


def main():
    c = pd.read_csv(HERE / "results/threedi_composition.csv.gz")
    p = c.pivot_table(index=["family", "protein"], columns="method",
                      values=["entropy (bits)", "coil fraction", "residues in coil runs >=5"])
    t = pd.DataFrame({
        "gap": [GAP[i] for i in p.index],
        "alignment recovery": [RECOVERY[i[1]] for i in p.index],
        "entropy deficit": p[("entropy (bits)", "ColabFold")] - p[("entropy (bits)", "ESM3Di")],
        "coil excess": p[("coil fraction", "ESM3Di")] - p[("coil fraction", "ColabFold")],
        "coil-run excess": (p[("residues in coil runs >=5", "ESM3Di")]
                            - p[("residues in coil runs >=5", "ColabFold")])}).reset_index()
    rows = [{"predictor": k, "scope": "pooled (13 classes)", "n": len(t), "Spearman with gap": spearman(t[k], t["gap"])}
            for k in ("entropy deficit", "coil excess", "coil-run excess", "alignment recovery")]
    for f, d in t.groupby("family"):
        for k in ("entropy deficit", "alignment recovery"):
            rows.append({"predictor": k, "scope": f, "n": len(d), "Spearman with gap": spearman(d[k], d["gap"])})
    corr = pd.DataFrame(rows)
    t.round(4).to_csv(HERE / "results/entropy_vs_gap.csv", index=False)
    corr.round(3).to_csv(HERE / "results/entropy_vs_gap_correlations.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.sort_values("gap").round(3).to_string(index=False)); print()
    print(corr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

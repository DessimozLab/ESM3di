"""Does ESM3Di predict the flavivirus glycoproteins better when they are given their native polyprotein
context?

In BFVD, these proteins appear largely as fragments of long polyproteins, so that is the context the model
was trained in. The benchmarks query the cleaved mature protein. If that mismatch matters, supplying native
flanking sequence should improve agreement with the structure-derived reference.

Flanking context is swept (0, 100, 250, 500 residues each side, and the whole polyprotein) to give a
dose-response rather than a binary comparison. The released predictor windows long inputs with 128-residue
overlap, so full polyproteins are handled natively.
"""
import csv, collections, sys
from pathlib import Path
import numpy as np, pandas as pd

ANALYSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
sys.path.insert(0, str(ANALYSES / "retraining_design"))
from prior_decoding import read_fasta, read_foldseek_ss
from evaluate_checkpoint import families

HERE = Path(__file__).resolve().parent
CSV = ANALYSES / "polyprotein_cut/dataset/Amarillovirales/flavivirus_export_2026-11-09.csv"
GLYCO_AA = ANALYSES / "phylogeny/flaviviridae/inputs/refolded_fullglyco_aa.fas"
REF3DI = "/scratch/fweikert/data/bfvd_overlap/3di/af2"
FLANKS = [0, 100, 250, 500, None]          # None = whole polyprotein


def reconstruct():
    rows = list(csv.DictReader(open(CSV)))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["UniProt ID"].rsplit("_", 1)[0]].append(r)
    poly = {}
    for k, segs in by.items():
        end = max(int(s["Range"].split("-")[1]) for s in segs)
        buf = ["X"] * end
        for s in sorted(segs, key=lambda x: int(x["Length"]), reverse=True):
            a, _ = (int(x) for x in s["Range"].split("-"))
            for i, c in enumerate(s["Sequence"]):
                if a - 1 + i < end:
                    buf[a - 1 + i] = c
        poly[k] = "".join(buf)
    return poly


def main():
    poly = reconstruct()
    protein_map, group_map, *_ = families()["Flaviviridae"]
    aa = {k.split()[0].removesuffix(".pdb"): v for k, v in read_fasta(GLYCO_AA)}
    ref = {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss(REF3DI).items()}

    matched = []
    for k, s in aa.items():
        if k not in protein_map or k not in ref or len(ref[k]) != len(s):
            continue
        for pk, p in poly.items():
            i = p.find(s)
            if i >= 0:
                matched.append({"id": k, "protein": protein_map[k], "poly": pk, "start": i,
                                "seq": s, "ref": ref[k], "polyseq": p})
                break
    print(f"{len(matched)} glycoproteins matched into a polyprotein: "
          f"{dict(collections.Counter(m['protein'] for m in matched))}", flush=True)

    from esm3di.inference.predictor import DEFAULT_HF_REPO, ESM3DiPredictor
    predictor = ESM3DiPredictor(DEFAULT_HF_REPO)

    rows = []
    for flank in FLANKS:
        inputs, meta = [], []
        for m in matched:
            p, i, L = m["polyseq"], m["start"], len(m["seq"])
            if flank is None:
                lo, hi = 0, len(p)
            else:
                lo, hi = max(0, i - flank), min(len(p), i + L + flank)
            inputs.append(p[lo:hi])
            meta.append((m, i - lo, L, (hi - lo)))
        preds = predictor.predict_batch(inputs, batch_size=4)
        for (m, off, L, wlen), pred in zip(meta, preds):
            sub = pred[off:off + L]
            if len(sub) != L:
                continue
            agree = float(np.mean([a == b for a, b in zip(sub, m["ref"])]))
            rows.append({"flank": "whole polyprotein" if flank is None else flank,
                         "flank_n": 9999 if flank is None else flank,
                         "id": m["id"], "protein": m["protein"], "length": L,
                         "input length": wlen, "agreement with reference": agree,
                         "coil fraction": float(np.mean([c == "D" for c in sub]))})
        d = pd.DataFrame([r for r in rows if r["flank_n"] == (9999 if flank is None else flank)])
        print(f"  flank {str(flank):18s} mean input {d['input length'].mean():6.0f}  "
              f"agreement {d['agreement with reference'].mean():.4f}  "
              f"coil {d['coil fraction'].mean():.3f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results/context_sweep.csv", index=False)
    pd.set_option("display.width", 200)
    piv = df.pivot_table(index="protein", columns="flank", values="agreement with reference")
    order = [c for c in [0, 100, 250, 500, "whole polyprotein"] if c in piv.columns]
    print("\n=== agreement with the structure-derived reference, by class ===")
    print(piv[order].round(4).to_string())
    print("\n=== coil fraction of the predicted 3Di ===")
    print(df.pivot_table(index="protein", columns="flank", values="coil fraction")[order].round(4).to_string())


if __name__ == "__main__":
    main()

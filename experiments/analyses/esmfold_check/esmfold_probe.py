"""Small-scale existence test: does ESMFold -- the strongest available single-sequence, MSA-distilled
structure predictor -- recover the folds ESM3Di fails on?

ESMFold is a 3B protein language model with a folding head, trained on PDB plus AlphaFold2 distillation.
It is the same paradigm as ESM3Di (single sequence in, MSA-derived structure as supervision) at ~10x the
scale and with a full structure module instead of a 3Di classifier. If it recovers flavivirus E2 or
rhabdovirus M, the information is extractable from a single sequence and the gap is closable. If it fails,
that is convergent evidence but not proof, since ESMFold is general-purpose rather than viral.

A few proteins per class only -- this is a rough read, not a benchmark.
"""
import argparse, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ANALYSES = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSES / "capacity_probe"))
from probe import load_data

HERE = Path(__file__).resolve().parent
WORK = Path("/scratch/fweikert/esmfold"); WORK.mkdir(exist_ok=True)
PDB = WORK / "pdb"; PDB.mkdir(exist_ok=True)
FOLDSEEK = "/scratch/fweikert/phylogeny/flaviviridae/.snakemake_conda/866b21b8980960999ad4b71443d8f6bd_/bin/foldseek"
# gap-set proteins that fail, plus guard-set proteins that work, matched for a contrast
CLASSES = [("Flaviviridae", "E2"), ("Rhabdoviridae", "M"), ("Rhabdoviridae", "N"), ("Picornaviridae", "VP1")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=420)
    a = ap.parse_args()

    recs = load_data()
    rng = np.random.default_rng(0)
    chosen = []
    for fam, prot in CLASSES:
        pool = [r for r in recs if r["family"] == fam and r["protein"] == prot and len(r["aa"]) <= a.max_len]
        pool.sort(key=lambda r: r["id"])
        idx = rng.choice(len(pool), min(a.per_class, len(pool)), replace=False)
        chosen += [pool[i] for i in idx]
    print(f"{len(chosen)} proteins, median length {int(np.median([len(r['aa']) for r in chosen]))}", flush=True)
    for fam, prot in CLASSES:
        n = sum(1 for r in chosen if r["family"] == fam and r["protein"] == prot)
        print(f"   {fam} {prot}: {n}", flush=True)

    from transformers import AutoTokenizer, EsmForProteinFolding
    tok = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
    model = model.cuda().eval()
    model.esm = model.esm.half()
    model.trunk.set_chunk_size(64)

    plddt = {}
    t0 = time.time()
    for i, r in enumerate(chosen):
        out_pdb = PDB / f"{r['id'].replace('/', '_')}.pdb"
        if not out_pdb.exists():
            enc = tok([r["aa"]], return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                out = model(enc["input_ids"].cuda(), attention_mask=enc["attention_mask"].cuda())
            out_pdb.write_text(model.output_to_pdb(out)[0])
            plddt[r["id"]] = float(out["plddt"][0, :, 1].mean())
        print(f"  [{i+1}/{len(chosen)}] {r['id'][:46]:46s} len {len(r['aa']):4d} "
              f"({time.time()-t0:.0f}s)", flush=True)
    del model; torch.cuda.empty_cache()

    db = WORK / "esmfold_db"
    subprocess.run([FOLDSEEK, "createdb", str(PDB), str(db)], check=True, capture_output=True)
    sys.path.insert(0, str(ANALYSES / "state_prior_decoding"))
    from prior_decoding import read_foldseek_ss
    ef = {k.removesuffix(".pdb"): v for k, v in read_foldseek_ss(str(db)).items()}

    rows = []
    for r in chosen:
        key = r["id"].replace("/", "_")
        if key not in ef or r["esm3di"] is None:
            continue
        ref, pred_ef, pred_e3 = r["ref"], ef[key], r["esm3di"]
        n = min(len(ref), len(pred_ef), len(pred_e3))
        if abs(len(pred_ef) - len(ref)) > 2:
            print(f"  length mismatch {r['id']}: ref {len(ref)} esmfold {len(pred_ef)}")
        rows.append({"family": r["family"], "protein": r["protein"], "id": r["id"], "length": len(ref),
                     "ESMFold vs reference": float(np.mean([a_ == b_ for a_, b_ in zip(ref[:n], pred_ef[:n])])),
                     "ESM3Di vs reference": float(np.mean([a_ == b_ for a_, b_ in zip(ref[:n], pred_e3[:n])])),
                     "ESMFold pLDDT": plddt.get(r["id"], np.nan)})
    df = pd.DataFrame(rows)
    df.to_csv(HERE / "results/esmfold_vs_esm3di.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n=== per-residue 3Di agreement with the MSA-based reference ===")
    print(df.groupby(["family", "protein"])[
        ["ESMFold vs reference", "ESM3Di vs reference", "ESMFold pLDDT", "length"]]
        .agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()

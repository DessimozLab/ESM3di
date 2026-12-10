"""Sanity-check the stage-1 viral MLM backbone (/scratch/fweikert/MLM_only) against stock ESM++ small:
same masked-token prediction task, on held-out viral proteins the MLM run never saw as 3Di targets."""
import sys
from pathlib import Path
import numpy as np, torch
from esm3di._core.checkpoints import load_mlm_model, get_tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "state_prior_decoding"))
from prior_decoding import read_fasta

MLM = "/scratch/fweikert/MLM_only"
STOCK = "Synthyra/ESMplusplus_small"
SETS = {"Flaviviridae glycoproteins":
            "/users/fweikert/ESM3di/experiments/analyses/phylogeny/flaviviridae/inputs/refolded_fullglyco_aa.fas",
        "Rhabdoviridae (Viro3D)": "/scratch/fweikert/viro3d/rhabdo_aa.fasta",
        "Picornaviridae (Viro3D)": "/scratch/fweikert/viro3d/picorna_aa.fasta"}
N, MASK_P, SEED = 200, 0.15, 0


def score(model, tok, seqs, device):
    g = torch.Generator().manual_seed(SEED)
    hit = tot = 0
    nll = 0.0
    for s in seqs:
        enc = tok(s[:1022], return_tensors="pt")
        ids = enc["input_ids"].to(device)
        special = torch.tensor(tok.all_special_ids, device=device)
        can_mask = ~torch.isin(ids, special)
        r = torch.rand(ids.shape, generator=g).to(device)
        sel = can_mask & (r < MASK_P)
        if not sel.any():
            continue
        inp = ids.clone()
        inp[sel] = tok.mask_token_id
        with torch.no_grad():
            logits = model(input_ids=inp, attention_mask=enc["attention_mask"].to(device)).logits
        lg = logits[sel].float()
        gold = ids[sel]
        hit += (lg.argmax(-1) == gold).sum().item()
        nll += torch.nn.functional.cross_entropy(lg, gold, reduction="sum").item()
        tot += sel.sum().item()
    return hit / tot, float(np.exp(nll / tot)), tot


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ref, _, _ = load_mlm_model(STOCK)
    tok = get_tokenizer(ref, hf_model=STOCK)
    del ref
    rng = np.random.default_rng(SEED)
    data = {}
    for name, path in SETS.items():
        recs = [v for _, v in read_fasta(path)]
        idx = rng.choice(len(recs), min(N, len(recs)), replace=False)
        data[name] = [recs[i] for i in idx]

    print(f"{'set':30s} {'model':10s} {'accuracy':>9s} {'perplexity':>11s} {'masked':>8s}")
    for tag, path in (("stock", STOCK), ("viral MLM", MLM)):
        model, base, report = load_mlm_model(path)
        if report is not None:
            print(f"  [{tag}] transferred {report.copied} tensors from {path} onto {base}"
                  f"; partial {len(report.partially_copied)}, missing {len(report.missing)}", flush=True)
        model = model.to(device).eval()
        for name, seqs in data.items():
            a, p, t = score(model, tok, seqs, device)
            print(f"{name:30s} {tag:10s} {a:9.4f} {p:11.3f} {t:8d}", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

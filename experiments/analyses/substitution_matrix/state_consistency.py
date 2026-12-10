"""Per-state homologue reproducibility, to separate a real consistency difference from a log-odds
artifact of ESM3Di's more concentrated background distribution."""
import sys; sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from fit_matrix import collect_counts, build_matrix, read_matrix, STATES, IDX, REFMAT, TAGS
rows = []
for src in ("ColabFold", "ESM3Di"):
    cl = [m for f in TAGS for m in collect_counts(f, src).values()]
    S, p, q = build_matrix(cl)
    for i, c in enumerate(STATES):
        rows.append({"state": c, "source": src, "background p(a)": p[i],
                     "P(partner=a | a)": q[i, i] / p[i], "self-score s(a,a)": S[i, i]})
d = pd.DataFrame(rows).pivot(index="state", columns="source")
d.columns = [f"{b} {a}" for a, b in d.columns]
d = d[["ColabFold background p(a)", "ESM3Di background p(a)",
       "ColabFold P(partner=a | a)", "ESM3Di P(partner=a | a)",
       "ColabFold self-score s(a,a)", "ESM3Di self-score s(a,a)"]]
pd.set_option("display.width", 200)
print(d.round(3).to_string())
print()
for src in ("ColabFold", "ESM3Di"):
    w = d[f"{src} background p(a)"]
    cond = d[f"{src} P(partner=a | a)"]
    print(f"{src:10s} frequency-weighted P(partner=a|a) = {float((w*cond).sum()/w.sum()):.4f}"
          f"   unweighted mean self-score = {d[f'{src} self-score s(a,a)'].mean():.2f}")

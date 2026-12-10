"""Fill the README's SCOPe section from results/scope_sweep_subset.csv (or the full run if present)."""
import pathlib
import pandas as pd

RESULTS = pathlib.Path("results")
full = RESULTS / "scope_sweep.csv"
# scope_sweep.py appends a row per (method, gap-open), so the full-set file exists long before it is usable.
# Regenerating the section from a partial file would publish a comparison whose arms are not both present.
COMPLETE = {(m, g) for m in ("ESM3Di", "ProstT5", "structure 3Di") for g in (10, 12, 14, 16)}
if full.exists():
    _d = pd.read_csv(full)
    subset = not (COMPLETE <= set(zip(_d["method"], _d["gap open"])))
    if subset:
        print(f"full-set sweep still running ({len(_d)}/{len(COMPLETE)} points); keeping the subset section")
else:
    subset = True
df = pd.read_csv(RESULTS / ("scope_sweep_subset.csv" if subset else "scope_sweep.csv"))
scale = "4,000-domain subset" if subset else "full 15,966-domain set"
LEVELS = [("SCOPe family sensitivity", "family"), ("SCOPe superfamily sensitivity", "superfamily"),
          ("SCOPe fold sensitivity", "fold")]

rows = ["| 3Di source | gap-open | family | superfamily | fold |", "|---|---|---|---|---|"]
for method in ["ESM3Di", "ProstT5", "structure 3Di"]:
    d = df[df["method"] == method].sort_values("gap open")
    if d.empty:
        continue
    for _, r in d.iterrows():
        bold = "**" if r["gap open"] in (10, 12) else ""
        rows.append(f"| {method} | {bold}{int(r['gap open'])}{bold} | {r[LEVELS[0][0]]:.4f} "
                    f"| {bold}{r[LEVELS[1][0]]:.4f}{bold} | {r[LEVELS[2][0]]:.4f} |")
table = "\n".join(rows)

deltas = []
for method in ["ESM3Di", "ProstT5", "structure 3Di"]:
    d = df[df["method"] == method].set_index("gap open")
    if 10 not in d.index or 12 not in d.index:
        continue
    deltas.append("| " + method + " | " + " | ".join(
        f"{d.loc[12, col] - d.loc[10, col]:+.4f}" for col, _ in LEVELS) + " |")
delta_table = ("| 3Di source | family | superfamily | fold |\n|---|---|---|---|\n" + "\n".join(deltas))

section = f'''## 3. General regression guard: SCOPe40 viral

The viral-family benchmarks are four clades. Before changing a documented default, the general
structural-recognition benchmark has to agree. Sensitivity up to the first false positive at family,
superfamily and fold level, **{scale}**, globally unique hierarchy labels, each method searched against its
own database ([results/scope_sweep{"_subset" if subset else ""}.csv](results/scope_sweep{"_subset" if subset else ""}.csv)):

{table}

Change from gap-open 10 to 12:

{delta_table}

**Nothing gains anywhere that matters.** All three 3Di sources lose superfamily sensitivity, monotonically
across the whole grid. Family sensitivity is flat to four decimals, and fold sensitivity moves by +0.0001
and +0.0002 for ESM3Di and ProstT5 — inside the noise of a statistic whose absolute value is 0.003-0.004 —
while falling 0.0010 for structures, a 9 % relative loss. ESM3Di loses the least — about half what the
other two lose — which is the family-benchmark mechanism seen from the other side: the method carrying the
most alignment over-extension pays the smallest net penalty when that over-extension is trimmed. But "loses
least" is not "gains", and on this benchmark there is no spurious-hit problem for the penalty to fix.

This is the result that bounds the search recommendation. `--gap-open 12` is **a correction for a specific
calibration pathology — ESM3Di's inflated non-homologous background on viral protein families — not a better
setting in general.** Recommend it for distant-homologue search on predicted 3Di, where the
pathology is what limits precision; do not recommend it as a blanket Foldseek setting.

![SCOPe sensitivity against gap-open](figures/gap_open_scope.png)
'''

if subset:
    section += '''
**Read the method ranking with care at this scale.** ESM3Di's superfamily sensitivity here (0.4800) sits only
0.004 behind structure-derived 3Di (0.4841), where the full 15,966-domain set puts that gap at −0.032
([FINDINGS 10](../FINDINGS.md)) — eight times larger. Sensitivity up to the first false positive is not
scale-invariant ([FINDINGS 11](../FINDINGS.md)): a larger database gives more chances of an early false
positive and penalises the weaker method more. **The subset understates how far ESM3Di sits behind
structures, and these numbers should not be quoted as a method comparison.** The gap-open contrast is
unaffected, because it is measured within one scale. The full-set run is queued
([run_all.sbatch](run_all.sbatch) stage 3) and will replace this section when it completes.
'''

readme = pathlib.Path("README.md")
text = readme.read_text()
start = text.index("## 3. General regression guard")
end = text.index("---\n\n## Verdict")
readme.write_text(text[:start] + section + "\n" + text[end:])
print(f"README section 3 written ({scale})")

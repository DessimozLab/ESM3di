# Distant homologues in Viro3D virus families

**Question.** On the *Flaviviridae* glycoproteins (`../flaviviridae/flaviviridae_group_auc.ipynb`) ESM3Di
recognises distant homologues better than ProstT5 and MMseqs2 but clearly less well than 3Di from AlphaFold2
structures. Is that specific to those glycoproteins, or general for fast-evolving viral proteins below the
twilight zone? This folder runs the same benchmark on independent data from one source, Viro3D: other proteins,
other families, another structure source. Six families from four ICTV realms were screened; the
*Rhabdoviridae*, *Picornaviridae* and *Orthoherpesviridae* passed the go/no-go check and were evaluated.

**Notebooks** (go/no-go, twilight zone, distant-homologue AUC and sensitivity, by protein and identity, false
positives, 3Di agreement; figures in `figures/`):
- [rhabdoviridae_distant_homologs.ipynb](rhabdoviridae_distant_homologs.ipynb) (script version of the same
  numbers: [evaluate_rhabdoviridae.py](evaluate_rhabdoviridae.py))
- [picornaviridae_distant_homologs.ipynb](picornaviridae_distant_homologs.ipynb)
- *Orthoherpesviridae*: script only, [evaluate_orthoherpesviridae.py](evaluate_orthoherpesviridae.py)

**Data.** Viro3D (Litvin et al. 2025, *Mol Syst Biol*, doi:10.1038/s44320-025-00147-9; Zenodo
10.5281/zenodo.15622906): ColabFold models (with MSAs, the analogue of the AlphaFold2 reference) of the proteins
of one exemplar virus per ICTV species. Selection, models and searches: [prepare_viro3d.py](prepare_viro3d.py).

**Labels independent of similarity.** Protein identity comes from GenBank product or peptide names and is
checked by genome position, not by a sequence or structure search:
- *Rhabdoviridae* (N, P, M, G) and *Paramyxoviridae* (N, P, M, F): the labelled genes of a species must follow the
  conserved mononegavirus gene order (N < P < M < G/F on one segment). Excluded: non-structural glycoproteins
  (GNS), attachment proteins, hypothetical/putative products.
- *Phenuiviridae*: N (S segment), the glycoprotein precursor GPC with the class II fusion protein Gc (M segment)
  and three Pfam-annotated regions of L (L segment; RdRp domain, N-terminal endonuclease, DUF3770) must lie on
  three different segments. Excluded: NSs/NSm (not homologous across genera), hypothetical/putative products.
  The L regions are labelled by a sequence profile (Pfam), which favours sequence methods.
- *Picornaviridae* (VP1, 2B, 2C, 3A, 3C, 3D): mature peptides of the polyprotein in polyprotein order, one genome
  record per species (63 species with annotated peptides). Excluded: VP2 and VP3 (same jelly-roll fold as VP1),
  VP4 and 3B/VPg (too short), 2A (unrelated proteins in different genera).
- *Papillomaviridae* (E1, E2, E6, E7, L1, L2; Monodnaviria): the conserved genome order E6 < E7 < E1 < E2 <
  L2 < L1 on one strand. Excluded: the ambiguous "early protein" / "late protein" / "transforming protein"
  annotations, and E4/E5 (short and variable).
- *Orthoherpesviridae* (Duplodnaviria: major capsid protein, DNA polymerase catalytic subunit, capsid portal
  protein, capsid maturation protease, glycoprotein B, small capsid protein, uracil-DNA glycosylase, dUTPase):
  **labels rest on functional annotation alone**, because herpesvirus gene order is rearranged between
  subfamilies so no positional check is possible. Functional annotation is homology-derived, which is the
  circularity objected to elsewhere in this folder; it is milder here because the eight classes are grossly
  distinct, so the negatives are unambiguous. Treat this family as supporting, not primary.

In every family: species with two proteins of one label dropped, models with ColabFold pLDDT < 50 dropped.

**Go/no-go** ([go_no_go.py](go_no_go.py); `results/go_no_go_colabfold_*.txt`), fixed before the comparison: pairs
of the same protein from other genera must be mostly below 20-25% identity, and ColabFold 3Di must not already
find nearly all of them.

| | identity of distant pairs (median; < 20%) | ColabFold 3Di sensitivity to 1st FP | decision |
|---|---|---|---|
| *Paramyxoviridae* N, P, M, F (269) | 25%; 27% | 0.990 | stop: at the edge of the twilight zone, saturated |
| *Phenuiviridae* N, GPC, L regions (520) | 31%; 14% | 0.992 | stop: above the twilight zone, saturated (GPC: 20%, 100% detected) |
| *Rhabdoviridae* N, P, M, G (578) | 17%; 68% | 0.947 | go |
| *Picornaviridae* VP1, 2B, 2C, 3A, 3C, 3D (353) | 20.5%; 47% | 0.769 | go |
| *Papillomaviridae* E1, E2, E6, E7, L1, L2 (338) | 32%; 3% | 0.988 | stop: above the twilight zone, saturated |
| *Orthoherpesviridae* 8 core proteins (385) | 27%; 20% | 0.922 | go, marginal |

Within most families the genera are not divergent enough, or structure 3Di already finds everything; a
family-level benchmark separates methods only in very old families. The check was applied per family; per
protein, the *Picornaviridae* turned out to be split into proteins that every 3Di method finds and proteins none
finds (below), which a per-protein check would have flagged.

**Searches** (`prepare_viro3d.py`): Foldseek all-vs-all (`--exhaustive-search --alignment-type 2 -e inf`) on
ColabFold, ESM3Di and ProstT5 3Di, MMseqs2 (`--prefilter-mode 2 -e inf`); scored as the flavi notebook. Distant
homologues: same protein, other genus; negatives: pairs of different proteins; identity is the amino-acid
identity over the ColabFold Foldseek alignment. Intervals: 95% bootstrap over sequences (AUC) or queries
(sensitivity).

## Results: Rhabdoviridae (2026-11-18)

578 proteins, 36 genera; 40,358 distant pairs, 123,447 pairs of different proteins.

| | distant AUC (E-value) | sensitivity to 1st FP | distant detected at E < 1e-3 | other-protein pairs at E < 1e-3 |
|---|---|---|---|---|
| ColabFold 3Di | 0.986 (0.977-0.993) | 0.943 | 85.9% | 0 |
| ESM3Di | 0.951 (0.936-0.966) | 0.735 | 72.2% | 135 |
| ProstT5 | 0.916 (0.894-0.937) | 0.604 | 51.7% | 4 |
| MMseqs2 | 0.845 (0.817-0.875) | 0.559 | 57.0% | 0 |

ESM3Di - ProstT5: +0.035 (0.024 to 0.050); ESM3Di - ColabFold: -0.035 (-0.045 to -0.024). *Flaviviridae* for
comparison: AlphaFold2 0.976, ESM3Di 0.875, ProstT5 0.846, MMseqs2 0.774 (sensitivity 0.85 / 0.46 / 0.34 / 0.35).

By protein, sensitivity to the first false positive, with the median identity of the distant pairs and agreement
of the predicted 3Di with ColabFold 3Di ([results/rhabdoviridae_by_protein.csv](results/rhabdoviridae_by_protein.csv),
[results/rhabdoviridae_3di_agreement_by_protein.csv](results/rhabdoviridae_3di_agreement_by_protein.csv)):

| protein | identity | ColabFold | ESM3Di | ProstT5 | MMseqs2 | ESM3Di 3Di = ColabFold 3Di | ColabFold MSA depth (median) |
|---|---|---|---|---|---|---|---|
| N | 22.5% | 0.997 | 0.995 | 0.922 | 0.840 | 0.353 | 208 |
| G | 17.7% | 0.987 | 0.984 | 0.952 | 0.854 | 0.402 | 46 |
| M | 13.9% | 0.985 | **0.563** | 0.176 | 0.247 | 0.403 | 58 |
| P | 12.6% | 0.698 | **0.101** | 0.100 | 0.030 | 0.525 | 21 |

Below 20% identity: AUC 0.982 / 0.932 / 0.881 / 0.777, detected 80% / 61% / 34% / 38% (ColabFold / ESM3Di /
ProstT5 / MMseqs2); between 20% and 35% all methods detect 89-99%. The 135 ESM3Di false positives are almost all
M queries hitting G (233 of 245 directed hits; alignments of ~200 residues at 10% identity).

## Results: Picornaviridae (2026-11-18)

353 proteins, 63 species, 32 genera; 9,679 distant pairs, 51,873 pairs of different proteins.

| | distant AUC (E-value) | sensitivity to 1st FP | distant detected at E < 1e-3 | other-protein pairs at E < 1e-3 |
|---|---|---|---|---|
| ColabFold 3Di | 0.937 (0.903-0.961) | 0.773 | 71.1% | 0 |
| ESM3Di | 0.927 (0.899-0.953) | 0.764 | 70.8% | 0 |
| ProstT5 | 0.928 (0.900-0.953) | 0.752 | 69.1% | 0 |
| MMseqs2 | 0.860 (0.813-0.896) | 0.628 | 52.2% | 1 |

ESM3Di - ColabFold: -0.010 (-0.019 to -0.001); ESM3Di - ProstT5: -0.001 (-0.011 to 0.010); ESM3Di - MMseqs2:
+0.067 (0.048 to 0.089).

| protein | identity | ColabFold | ESM3Di | ProstT5 | MMseqs2 |
|---|---|---|---|---|---|
| VP1 (capsid) | 16.0% | 1.000 | 1.000 | 0.946 | 0.509 |
| 2B (membrane) | 16.9% | 0.289 | 0.281 | 0.239 | 0.231 |
| 2C (helicase) | 25.2% | 1.000 | 1.000 | 1.000 | 1.000 |
| 3A (membrane) | 17.1% | 0.281 | 0.232 | 0.255 | 0.118 |
| 3C (protease) | 19.0% | 1.000 | 1.000 | 1.000 | 0.866 |
| 3D (polymerase) | 30.5% | 1.000 | 1.000 | 1.000 | 1.000 |

Below 20% identity ESM3Di detects 54% of the distant pairs at E < 1e-3, as ColabFold 3Di (55%) and ProstT5 (51%),
against 13% for MMseqs2 ([results/picornaviridae_by_identity.csv](results/picornaviridae_by_identity.csv)).

## Conclusion

- **3Di against amino-acid search.** In all three families evaluated so far (with the *Flaviviridae*), every 3Di
  method recognises distant homologues below 20% identity far better than MMseqs2 (e.g. picornavirus VP1 at 16%:
  1.000 against 0.509).
- **ESM3Di against structure 3Di.** Where a protein is well folded, ESM3Di matches structure 3Di (rhabdovirus N
  and G, picornavirus VP1, 2C, 3C, 3D). The gap of the *Flaviviridae* glycoproteins recurs in the *Rhabdoviridae*
  M and P (0.56 and 0.10 against 0.99 and 0.70) but has no counterpart in the *Picornaviridae*, whose difficult
  proteins (2B, 3A) are hard for structure 3Di too. The gap is therefore protein-specific, concentrated in small,
  fast-evolving or partly disordered proteins, not a general shortfall below the twilight zone.
- **ESM3Di against ProstT5.** Ahead in the *Flaviviridae* and *Rhabdoviridae* (+0.03 AUC in each), level in the
  *Picornaviridae*, where both reach the ceiling on most proteins.

Two observations bear on training (*Rhabdoviridae*):
- The gap does not follow MSA depth (G has a shallower MSA than M, yet no gap), so "AlphaFold2 wins through its
  MSA" does not explain it on its own.
- Per-residue agreement with structure 3Di does not predict search usefulness: N has the lowest agreement
  (0.35) and no gap, P the highest (0.53) and the largest. Per-residue accuracy, the training objective, is a poor
  proxy for what search needs, which supports a search-aligned training objective over more of the same training.

Limitations: labels from annotation plus genome position (not expert-curated groups); ColabFold models of ICTV
exemplars, most of which are probably in BFVD (overlap not measured); poorly folded members (pLDDT < 50) left
out; *Picornaviridae* restricted to the 63 species with annotated peptides and dominated by *Enterovirus*.

## Results: Orthoherpesviridae (2026-11-26)

385 proteins, 62 species, 14 genera, 8 core proteins; 7,740 distant pairs, 64,800 pairs of different proteins.
Run to test whether the deficit seen in the RNA virus families is realm-dependent, since every other benchmark
here is *Riboviria*. [evaluate_orthoherpesviridae.py](evaluate_orthoherpesviridae.py),
`results/orthoherpesviridae_*.csv`.

| | distant AUC (E-value) | sensitivity to 1st FP | distant detected at E < 1e-3 | other-protein pairs at E < 1e-3 |
|---|---|---|---|---|
| ColabFold 3Di | 0.967 (0.940-0.984) | 0.922 | 91.3% | 0 |
| ESM3Di | 0.956 (0.925-0.977) | 0.914 | 89.8% | 67 |
| ProstT5 | 0.963 (0.940-0.981) | 0.909 | 88.0% | 7 |
| MMseqs2 | 0.938 (0.899-0.969) | 0.897 | 88.0% | 0 |

ESM3Di - ColabFold: -0.011 (-0.019 to -0.004); ESM3Di - ProstT5: -0.008 (-0.015 to -0.000); ESM3Di - MMseqs2:
+0.017 (0.008 to 0.029).

Sensitivity to the first false positive by protein:

| protein | median identity | ColabFold | ESM3Di | ProstT5 | MMseqs2 |
|---|---|---|---|---|---|
| dUTPase | 17.4% | 1.000 | 1.000 | 1.000 | 0.839 |
| small capsid protein | 18.1% | **0.341** | **0.281** | 0.300 | 0.303 |
| capsid maturation protease | 21.5% | 0.994 | 0.984 | 0.924 | 0.982 |
| capsid portal protein | 21.7% | 1.000 | 1.000 | 1.000 | 1.000 |
| glycoprotein B | 26.1% | 1.000 | 1.000 | 1.000 | 1.000 |
| major capsid protein | 26.2% | 1.000 | 1.000 | 1.000 | 1.000 |
| DNA polymerase | 32.9% | 1.000 | 1.000 | 1.000 | 1.000 |
| uracil-DNA glycosylase | 40.6% | 1.000 | 1.000 | 1.000 | 1.000 |

**No realm-specific deficit.** Seven of the eight proteins are recognised completely by every 3Di method,
ESM3Di included, and the one that is not - the 114-residue small capsid protein - defeats structure-derived
3Di as well (0.341). That is the same shape as the *Picornaviridae*: well-folded proteins with ancient folds at
ceiling, one small protein hard for everyone. The aggregate gap to structures is 0.008 in sensitivity.

**But this is weak evidence of absence.** The benchmark is near-saturated: structure 3Di reaches 0.922 and
seven of eight proteins sit at exactly 1.000, so there is little room for a deficit to show. It rules out a
large *Duplodnaviria*-specific deficit, not a modest one. ESM3Di's 67 spurious cross-protein hits against
ColabFold's 0 and ProstT5's 7 is the one place it looks worse, matching the pattern in the *Rhabdoviridae*.

Also note that *Papillomaviridae* - the better-labelled of the two new families, and the only *Monodnaviria*
candidate with enough genera - failed the go/no-go, so that realm remains untested.

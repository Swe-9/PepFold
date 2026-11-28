# PepFold small-protein model (30-80 residues): results

Date: 2026-11-25. Free hardware only: one Apple M2 laptop (8 GB). No paid compute.

## What it is

PepFold is a from-scratch PyTorch re-implementation of the AlphaFold 2 network: Evoformer
(MSA/pair attention, triangle updates) plus a structure module with Invariant Point Attention, recycling and
pLDDT confidence. It has 1.28 M parameters and takes frozen ESM-2 150M protein-language-model features as input.
It does not need an MSA. It predicts backbone atoms (N, Cα, C, O, virtual Cβ) for one chain.

## Training

| Stage | Data | Steps | Hardware time |
| --- | --- | --- | --- |
| 1. General pre-training | 4,000 PDB chains (40-256 aa, X-ray ≤ 2.5 Å, one per 30 % cluster, released < 2021) | 11,000 | ~23 h |
| 2. Small-protein fine-tune | 2,276 PDB chains of **30-80 aa** (X-ray ≤ 2.5 Å or NMR, one per 30 % cluster, released < 2021) + 979 general chains ≤ 120 aa | 35,000 | ~19 h |

Final checkpoint: `runs/small/final_step35000.pt`. The website serves `runs/small/best.pt`, which is the same step.

## Test set (never seen in training)

There are **253 PDB chains of 30-80 aa released on or after 2022-01-01**. Each comes from a different 30 % sequence-identity
cluster. **No cluster member was released before 2022**, so no training homolog above 30 % identity exists. 128 are X-ray, 125 are NMR.
PepFold runs in single-sequence mode with ESM-2 features and 3 recycles. Scores are computed against the deposited
experimental structure.

## Results

| Model | Correct fold (TM ≥ 0.5) | Within 4 Å RMSD | mean TM-score | mean lDDT-Cα | median RMSD |
| --- | --- | --- | --- | --- | --- |
| Straight-chain baseline | — | — | 0.12 | — | — |
| General model (stage 1) | 6 / 253 (2 %) | 20 | 0.28 | 0.43 | 7.6 Å |
| Small model, step 3,000 | 106 / 253 (42 %) | 102 | 0.46 | 0.59 | 5.2 Å |
| Small model, step 20,000 | 138 / 253 (55 %) | 132 | 0.54 | 0.68 | 3.7 Å |
| **Small model, step 35,000 (final)** | **142 / 253 (56 %)** | **129** | **0.54** | **0.70** | **3.8 Å** |

Breakdown for the final model:

| Subset | n | mean TM | Correct fold |
| --- | --- | --- | --- |
| 30-50 aa | 104 | 0.44 | 39 (38 %) |
| 51-65 aa | 60 | 0.59 | 39 (65 %) |
| 66-80 aa | 89 | 0.63 | 64 (72 %) |
| X-ray targets | 128 | 0.63 | 91 (71 %) |
| NMR targets | 125 | 0.46 | 51 (41 %) |

**Confidence is calibrated.** pLDDT correlates with true lDDT at Pearson r = 0.87.

| PepFold pLDDT | Predictions | Correct fold |
| --- | --- | --- |
| ≥ 80 | 118 | 94 (80 %) |
| ≥ 70 | 173 | 131 (76 %) |
| ≥ 60 | 207 | 140 (68 %) |

Best predictions reach near-experimental accuracy, for example 8AU0 (42 aa, TM 0.96, 0.4 Å), 30RF (70 aa, TM 0.93,
0.8 Å) and 7UG2 (59 aa, TM 0.92, 0.7 Å). The worst cases are short NMR chains (31-39 aa, TM about 0.14). Those chains are often
flexible and lack a single well-defined fold.

## How to use it

```
cd minifold
.venv/bin/python web/server.py --port 8000     # http://127.0.0.1:8000
```
Sequences of 30-80 aa go to the small-protein model automatically. Other lengths use the general model. The
AlphaFold DB / ESMFold structure is shown as the reference, and PepFold is scored against it.

## Limits (be honest when presenting)

- **Not AlphaFold-level.** About 56 % correct folds on unseen small proteins, against near-complete coverage from AlphaFold 2. For
  30-50 aa the rate is 38 %.
- Backbone only: no side chains, ligands, nucleic acids or complexes.
- The training validation lDDT stopped improving at about 0.68 after step 20,000. Further gains need more data or compute.
  The Kaggle run (OpenProteinSet MSAs, 6,043 unique 30-80 aa sequences) only started on 2026-11-25 after about 20 h in the queue.
  Its results are not part of this report.
- The test set uses 30 % identity and date filtering. Structural similarity to training proteins was not filtered, so some
  test folds may resemble training folds.

Raw results: `reports/eval_small_step35000.json` (per-target), predicted PDBs in `reports/pdb_small_step35000/`.

## Update 2026-11-27 — one model for every length

The 650M small-protein model (`runs/small650/best.pt`) was scored on 100 longer time-split test chains (49–256 aa:
the general test set plus the 37 chains of 81–150 aa), single sequence, 3 recycles, against the experimental structure:

| Model | 81–150 aa (n = 37) | 151–256 aa (n = 59) | All 100 |
| --- | --- | --- | --- |
| 650M small-protein model | **27 (73 %)**, mean TM 0.65 | **38 (64 %)**, mean TM 0.61 | **66 (66 %)**, mean TM 0.62 |
| General model (`runs/tiny`) | 0 (0 %), mean TM 0.28 | 0 (0 %), mean TM 0.26 | 0 (0 %), mean TM 0.27 |

The general model is therefore dropped: the website uses the 650M model for every length (one 694 MB download).
On 30–150 aa overall PepFold is now 180 / 290 correct (62 %). Raw results: `reports/eval_long_small650.json`,
`reports/eval_long_general.json`.

## Update 2026-11-26 — structural-novelty check (fair accuracy)

The test set was filtered by sequence (30 % identity) and date only. `scripts/structural_filter.py` now TM-aligns every
test chain against all 9,263 chains used in any training run (TM normalised by the test chain). Only **42 / 253** test
chains have no training chain with TM ≥ 0.5, i.e. a genuinely new fold. Live 650M model, same predictions:

| Subset | n | Correct fold (TM ≥ 0.5) | Mean TM | Mean lDDT-Cα | Median RMSD | Mean pLDDT |
| --- | --- | --- | --- | --- | --- | --- |
| All test chains | 253 | 153 (60 %) | 0.57 | 0.72 | 3.4 Å | – |
| **Novel fold (no training homolog, TM < 0.5)** | **42** | **3 (7 %)** | **0.27** | **0.46** | **9.1 Å** | 60.5 |
| Fold seen in training (TM ≥ 0.5) | 211 | 150 (71 %) | 0.64 | 0.77 | 2.8 Å | 78.4 |

Correct-fold rate by the closest training structure: TM 0.5–0.6: 38 %, 0.6–0.7: 65 %, ≥ 0.7: 88 %.
The 42 novel chains are mostly short NMR peptides (38 NMR, median 41 aa). A seen-fold control of NMR chains ≤ 50 aa
scores 27 / 47 (57 %), so the drop comes from fold novelty, not just from length or method.

**Interpretation:** PepFold largely recognises folds it has seen in training and rarely predicts new folds. Its
pLDDT still flags this (60 vs 78), so low-confidence predictions should be treated as unreliable. The 60 % headline
number is an upper bound that mainly measures recall of known folds.

## Update 2026-11-25 — ESM-2 650M small model (now live)

Checkpoint `runs/small650/best.pt` (fine-tuned from the 35k small model with ESM-2 650M features, full-PDB 30–80 aa mix; best val lDDT-CA 0.713 at step 12,000 of 30,000). Same 253-chain test set, 3 recycles, paired with the previous model:

| | previous (step 35k) | new (650M) |
|---|---|---|
| Correct fold, first model (TM ≥ 0.5) | 142 / 253 | **153 / 253** |
| Correct fold, NMR-ensemble aware | 153 / 253 | **166 / 253** |
| Mean TM-score | 0.544 | **0.574** |
| Mean lDDT-CA | 0.697 | **0.721** |
| Median Cα RMSD | 3.8 Å | **3.4 Å** |
| pLDDT vs lDDT Pearson | 0.867 | 0.839 |

By length: 30–44 aa 35→40 correct, 45–59 aa 25→29, 60–80 aa 82→84. NMR targets 51→58, X-ray 91→95. Per target: 129 better / 54 worse (ΔTM > 0.02); 20 folds gained, 9 lost. Calibration is slightly weaker than before.

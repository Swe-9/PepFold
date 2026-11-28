# PepFold cloud training (AlphaFold-scale)

This folder turns PepFold into an AlphaFold 2-scale training run. It uses the same code as the laptop
pipeline, so a checkpoint trained here drops straight into the local website.

## Data: OpenProteinSet

[OpenProteinSet](https://registry.opendata.aws/openfold/) (CC BY 4.0) is the dataset
[OpenFold](https://doi.org/10.1038/s41592-024-02272-z) used to retrain AlphaFold 2.

| Item | Measured value (checked from this Mac, 2026-11-23) |
| --- | --- |
| Chains in `chain_data_cache.json` | 634,434 (release dates 1976-05-19 to 2021-12-15) |
| Kept by our filter (pre-2021, ≤ 9 Å, 10-2000 aa, low complexity removed) | 534,932 chains |
| Unique sequences among those (`--one-per-sequence`) | **109,118** (median length 233) |
| Alignment database | 12 shards, 0.645 TB, plus an index. Every chain has an entry. |
| MSA sources merged per chain | UniRef90 + BFD/Uniclust + MGnify (the same sources as AlphaFold 2) |

`prepare_openproteinset.py` reads only the bytes it needs from the public bucket, using HTTP range
requests, so no AWS account is required. It fetches coordinates from RCSB and writes the same
`structures/`, `msa/` and `manifest.json` layout as the laptop pipeline, plus
`sample_weights.json` (1/cluster size, AF2-style). A 30-chain smoke test on the Mac produced 30 of 30
chains with full MSAs (depth 895-1024) in 85 s. A cloud VM with 96 workers next to the bucket
(us-west-2) should be much faster. That is an estimate; I have not measured it.

Storage estimate: about 70 KB per chain (MSA capped at 1,024 rows), so 109k unique chains need about 8 GB.
The full 535k-chain set needs about 40 GB. A 100 GB disk is plenty; the earlier "terabytes" figure applies to
the raw alignments, which this script never stores.

## Model sizes

| Preset | Params | Notes |
| --- | --- | --- |
| `base` | 11.8 M | 12 Evoformer blocks, ESM-2 inputs, fits one 24-80 GB GPU |
| `af2` | 89.9 M | AlphaFold 2 widths (48 blocks, c_m 256, c_z 128). Needs A100/H100 80 GB |

## Compute and cost

Reference: OpenFold trained AlphaFold 2 from scratch on 44 A100s for about 50,000 GPU-hours. It reached about 90% of
final accuracy after about 1,500 GPU-hours and about 95% after about 2,500 GPU-hours (Ahdritz et al., Nature Methods 2024).

| Plan | GPUs | Wall time (approx.) | On-demand cost (approx.) |
| --- | --- | --- | --- |
| Pilot, `base`, 20k steps | 1 × A100 80GB | 1-2 days | $50-150 |
| Serious, `af2`, about 1,500 GPU-h | 8 × A100 80GB | about 8 days | AWS p4de $27.45/h → about $5,300; RunPod about $1.8/GPU-h → about $2,700 |
| Full AF2-level, about 2,500-5,000 GPU-h | 8 × H100 | 2-4 weeks | AWS p5 $55.04/h; marketplace GPUs are cheaper |

Prices come from a web search on 2026-11-23 and change often, so check your provider. These numbers are not quotes,
and PepFold has not yet been run on any of these machines. Treat them as planning estimates.

## Run

```bash
# on the VM, inside the copied PepFold folder
LIMIT=2000 STAGE=data bash scripts/cloud/launch.sh      # smoke test: a few minutes
STAGE=all PRESET=af2 bash scripts/cloud/launch.sh       # full data + training (resumable)
```

`train_ddp.py` provides: DDP across all GPUs, bf16 autocast, gradient checkpointing, cluster-balanced sampling,
crop 256, ≤ 128 MSA rows, recycles 0-3, warmup + cosine LR, validation lDDT-Cα every 2k steps, `last.pt`/`best.pt`
with automatic resume. It was smoke-tested on CPU with 1 process (60 steps plus resume); multi-GPU NCCL has not
been run yet.

## Bring the model home

```bash
scp vm:/data/runs/af2/best.pt PepFold/runs/cloud/best.pt
.venv/bin/python web/server.py --ckpt runs/cloud/best.pt
.venv/bin/python scripts/evaluate.py --ckpt runs/cloud/best.pt     # 2022+ time-split test set
```

The `af2` preset uses MSAs. For the website you will either want `use_msa` on (ColabFold search) or a
`base` + ESM-2 model, which needs no MSA at inference.

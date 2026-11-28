# Train PepFold for free on Kaggle

Kaggle's free tier provides 2 × NVIDIA T4 (16 GB each), 30 GPU-hours per week, 12 h per session and
20 GB of saved output per notebook. Accelerators and internet access require phone verification.

## One-time setup (about 5 minutes)

1. Sign up at <https://www.kaggle.com> (free).
2. **Settings → Phone verification.** GPU and internet access do not work without it.
3. **Settings → API → Create New Token.** This downloads `kaggle.json`. Then:
   ```bash
   mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   ```

## Train

```bash
cd minifold
bash scripts/kaggle/push_kaggle.sh          # starts session 1 (data + training, about 11 h)
bash scripts/kaggle/push_kaggle.sh status   # RUNNING / COMPLETE
bash scripts/kaggle/push_kaggle.sh          # after COMPLETE: start the next session, which resumes training
bash scripts/kaggle/push_kaggle.sh fetch    # download runs/kaggle/best.pt
.venv/bin/python web/server.py --ckpt runs/kaggle/best.pt
```

What each session does (`minifold_kaggle.py`):
1. Restores the previous session's data and checkpoint, if any.
2. Spends up to 1.5 h extending the OpenProteinSet training set, up to 20,000 unique PDB chains with full
   UniRef90/BFD/MGnify MSAs and about 1.5 GB on disk.
3. Trains the `base_msa` preset (11.7 M params, 12 Evoformer blocks) on both T4s with DDP for 9.5 h.
   Training stops cleanly before the 12 h limit and writes `last.pt` and `best.pt`.

## Limits

- 30 GPU-h per week means about 3 sessions per week, or about 30 h of 2×T4 compute. OpenFold reached about 90% of
  AlphaFold 2 accuracy after about 1,500 A100-hours. A T4 is several times slower than an A100, so free Kaggle
  produces a **much better PepFold than this Mac, but not AlphaFold-level accuracy**.
- T4s do not support fast bf16, so training runs in fp32. `af2` (90 M params) does not fit at a useful crop size.
- Verified locally: a full simulated session ran data, training, timed stop and saved output, and a second session
  resumed from it at step 80. The real Kaggle run (CUDA, 2-GPU DDP, upload/download through the Kaggle API) has not been
  executed yet, because it needs your account.

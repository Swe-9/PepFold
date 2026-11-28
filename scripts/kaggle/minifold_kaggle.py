# MiniFold on Kaggle (free: 2 x T4, 30 GPU-h/week, 12 h per session, 20 GB /kaggle/working)
#
# This script is the body of a Kaggle notebook (kernel). push_kaggle.sh uploads the MiniFold code as a
# Kaggle *dataset* ("minifold-code") and this kernel as a *script* kernel with GPU + internet enabled.
# Each "Save & Run" session:
#   1. copies the code, installs the two missing deps (gemmi, tmtools)
#   2. builds / extends the OpenProteinSet training set (MSAs + structures) into /kaggle/working/ops
#      - session 1 builds TRAIN_CHAINS chains; later sessions reuse the previous output (attach it as input)
#   3. trains with torchrun on both T4s for MAX_HOURS, resuming from the previous session's last.pt
#   4. leaves /kaggle/working/{ops, run} as the kernel output (<= 20 GB), which the next session attaches
#
# Settings (edit here or via env when testing locally):
import os
import shlex
import shutil
import subprocess
import sys

TRAIN_CHAINS = int(os.environ.get("TRAIN_CHAINS", "0"))       # 0 = all chains in the length range
PRESET = os.environ.get("PRESET", "base_plm650")               # ~12M params, ESM-2 650M + MSA inputs; fits a 16 GB T4
MAX_HOURS = float(os.environ.get("MAX_HOURS", "7.5"))          # data 1.5 h + ESM features 2 h + training: inside the 12 h limit
DATA_HOURS = float(os.environ.get("DATA_HOURS", "1.5"))        # cap on data preparation time per session
CROP = os.environ.get("CROP", "128")
MIN_LEN = os.environ.get("MIN_LEN", "30")   # PDB chains of 30-256 residues (small and medium proteins)
MAX_LEN = os.environ.get("MAX_LEN", "256")
PLM_HOURS = float(os.environ.get("PLM_HOURS", "2.0"))          # cap on ESM-2 650M feature computation per session
SINGLE_SEQ = os.environ.get("SINGLE_SEQ", "0.5")             # half of the steps without MSA: works for unknown sequences
RUN_NAME = os.environ.get("RUN_NAME", "run650")               # new run folder (the old base_msa run is kept in run/)
INIT = os.environ.get("INIT", "run/best.pt")                  # warm start: matching tensors of the session-1 model
MAX_MSA = os.environ.get("MAX_MSA", "64")
STEPS = os.environ.get("STEPS", "100000")

KAGGLE = os.path.exists("/kaggle")


def find_input(marker: str) -> str:
    """Kaggle mounts datasets at /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug> (and may
    unpack an extra folder level); return the directory that directly contains `marker`."""
    for root, dirs, files in os.walk("/kaggle/input"):
        if marker in files or marker in dirs:
            return root
        if root.count(os.sep) > 7:
            dirs[:] = []
    return ""


if KAGGLE:
    print("inputs:", [os.path.join(r, d) for r, ds, _ in os.walk("/kaggle/input") if r.count(os.sep) < 6 for d in ds],
          flush=True)
CODE_IN = (find_input("minifold") if KAGGLE else
           os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
WORK = "/kaggle/working" if KAGGLE else os.environ.get("WORK", "/tmp/kaggle_sim")
PREV = find_input("ops") if KAGGLE else os.environ.get("PREV", "")  # previous session output (has ops/, run*/)
if KAGGLE and not CODE_IN:
    raise SystemExit("MiniFold code dataset not found under /kaggle/input")
print(f"code: {CODE_IN}  previous output: {PREV or '(none)'}", flush=True)
CODE = os.path.join(WORK, "minifold") if KAGGLE else CODE_IN
DATA = os.path.join(WORK, "ops")
RUN = os.path.join(WORK, RUN_NAME)


def sh(cmd, **kw):
    print("$", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def main():
    os.makedirs(WORK, exist_ok=True)
    if KAGGLE:
        if os.path.exists(CODE):
            shutil.rmtree(CODE)
        # copy only the code folders (a top-level ignore of "data" would also drop the minifold/data package)
        os.makedirs(CODE)
        for item in ("minifold", "scripts", "tests"):
            shutil.copytree(os.path.join(CODE_IN, item), os.path.join(CODE, item),
                            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        need = ["minifold/data/msa.py", "minifold/data/pdb.py", "minifold/data/features.py", "minifold/model/minifold.py"]
        missing = [p for p in need if not os.path.exists(os.path.join(CODE, p))]
        if missing:
            raise SystemExit(f"code dataset incomplete, missing: {missing}")
        sh(f"{sys.executable} -m pip install -q gemmi tmtools")
    py = shlex.quote(sys.executable)
    q = shlex.quote

    # ---- carry over previous session's data + checkpoint
    if PREV and os.path.isdir(PREV):
        for sub in ("ops", "run", RUN_NAME):
            src, dst = os.path.join(PREV, sub), os.path.join(WORK, sub)
            if os.path.isdir(src) and not os.path.isdir(dst):
                print(f"restoring {src} -> {dst}", flush=True)
                shutil.copytree(src, dst)

    # ---- data (resumable; skips chains already prepared)
    sh(f"cd {q(CODE)} && timeout {int(DATA_HOURS * 3600)} {py} -u scripts/cloud/prepare_openproteinset.py "
       f"--out {q(DATA)} --one-per-sequence --min-len {MIN_LEN} --max-len {MAX_LEN} --limit {TRAIN_CHAINS} --workers 32 || true")
    for big in ("chain_data_cache.json", "alignment_db.index"):  # 600 MB of caches: do not keep in output
        p = os.path.join(DATA, big)
        if os.path.exists(p):
            os.remove(p)
    if not os.path.exists(os.path.join(DATA, "manifest.json")):
        # data step timed out before writing the manifest: build it from what exists
        import json

        ids = sorted(f[:-4] for f in os.listdir(os.path.join(DATA, "msa")) if f.endswith(".npz")
                     and os.path.exists(os.path.join(DATA, "structures", f)))
        json.dump({"train": ids, "test": []}, open(os.path.join(DATA, "manifest.json"), "w"))

    # ---- ESM-2 650M features on GPU (resumable across sessions)
    sh(f"cd {q(CODE)} && {py} -u scripts/cloud/build_plm_gpu.py --data {q(DATA)} --out-dir plm650 "
       f"--max-hours {PLM_HOURS} || true")

    # ---- train on all visible GPUs
    try:
        import torch

        ngpu = max(1, torch.cuda.device_count())
    except Exception:
        ngpu = 1
    launcher = f"{py} -m torch.distributed.run --standalone --nproc_per_node={ngpu}" if ngpu > 1 else py
    sh(f"cd {q(CODE)} && {launcher} scripts/cloud/train_ddp.py --data {q(DATA)} --preset {PRESET} --out {q(RUN)} "
       f"--steps {STEPS} --crop {CROP} --max-msa {MAX_MSA} --max-recycle 3 --val-every 1000 --n-val 50 "
       f"--max-hours {MAX_HOURS} --plm-dir plm650 --single-seq-frac {SINGLE_SEQ} "
       f"--init {q(os.path.join(WORK, INIT))} --init-partial")
    sh(f"du -sh {q(DATA)} {q(RUN)}")


if __name__ == "__main__":
    main()

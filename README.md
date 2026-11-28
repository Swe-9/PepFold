<div align="center">

<img src="docs/readme/logo.svg" alt="PepFold logo" width="96">

# PepFold

### Protein structure prediction that runs in your browser.

**An AlphaFold 2–style structure predictor, implemented from scratch in PyTorch,<br>
exported to ONNX and executed client-side with WebGPU and WebAssembly.**

**[▶ Live demo: swe-hf-pepfold.static.hf.space](https://swe-hf-pepfold.static.hf.space)** &nbsp;·&nbsp;
[Hugging Face Space](https://huggingface.co/spaces/Swe-HF/pepfold) &nbsp;·&nbsp;
[Model weights](https://huggingface.co/Swe-HF/pepfold-models) &nbsp;·&nbsp;
[Accuracy report](reports/small-protein-report.md)

<br>

[![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org)
[![ONNX Runtime Web](https://img.shields.io/badge/ONNX_Runtime_Web-1.31-005ced?logo=onnx&logoColor=white)](https://onnxruntime.ai/docs/tutorials/web/)
[![WebGPU](https://img.shields.io/badge/WebGPU-%2B_WASM_SIMD-0f766e?logo=webgpu&logoColor=white)](https://developer.mozilla.org/en-US/docs/Web/API/WebGPU_API)
[![JavaScript](https://img.shields.io/badge/JavaScript-ES2022-f7df1e?logo=javascript&logoColor=black)](https://developer.mozilla.org/en-US/docs/Web/JavaScript)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Tests](https://img.shields.io/badge/tests-14_passing-2ea44f?logo=pytest&logoColor=white)](tests/test_model.py)
[![Hugging Face Space](https://img.shields.io/badge/Live_on-Hugging_Face-ffd21e?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/Swe-HF/pepfold)

Designed and built by **Sweta Singh** &nbsp;·&nbsp; [![LinkedIn](https://img.shields.io/badge/LinkedIn-Sweta_Singh-0a66c2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sweta-singh-2956b1168/)

<br>

<img src="docs/readme/result.png" alt="PepFold result page: ubiquitin with its AlphaFold DB reference, pLDDT colouring and PAE map" width="880">

</div>

<br>

## Contents

[Live demo](#live-demo) · [Overview](#overview) · [Features](#features) · [Screenshots](#screenshots) · [Tech stack](#tech-stack) · [Architecture](#architecture) ·
[The model](#the-model) · [Training](#training) · [In-browser inference](#in-browser-inference) · [Analysis suite](#analysis-suite) ·
[Accuracy](#accuracy) · [Testing](#testing) · [Project structure](#project-structure) · [Getting started](#getting-started) ·
[Limitations](#limitations) · [Credits](#credits) · [Author](#author)

<br>

## Live demo

**[swe-hf-pepfold.static.hf.space](https://swe-hf-pepfold.static.hf.space)** is a free, always-on
[Hugging Face static Space](https://huggingface.co/spaces/Swe-HF/pepfold). There is no server behind it: the page is plain
HTML and JavaScript, and the networks run on your own computer.

1. **First visit:** the setup page downloads the models once (about 694 MB, cached by the browser) from the
   [Swe-HF/pepfold-models](https://huggingface.co/Swe-HF/pepfold-models) repository, while ubiquitin folds in 3D.
   *Skip for now* lets you browse the demo workspace and shared links without downloading anything.
2. **Predict:** paste a sequence or pick one of the 14 examples. A 76-residue protein takes about 8 seconds.
3. **Explore:** open the result for the 3D model, PAE map, comparison with AlphaFold DB, validation and uncertainty, then
   download the PDB or ZIP or share a link.

Use a recent desktop Chrome or Edge (WebGPU) with about 2 GB of free memory. Jobs and workspaces stay in your browser.

<br>

## Overview

PepFold predicts the 3D structure of a single protein chain from its amino-acid sequence. It re-implements the core of
[AlphaFold 2](https://www.nature.com/articles/s41586-021-03819-2) at small scale: input and recycling embedders, the
Evoformer, an Invariant Point Attention structure module, FAPE loss and confidence heads. The Evoformer, structure-module
and embedder classes are annotated with the matching algorithm numbers from the AlphaFold 2 supplementary information.

The trained networks are exported to [ONNX](https://onnxruntime.ai) and run **inside the visitor's browser**, so the web
app needs no inference server, GPU or account. For each job, PepFold:

1. looks up the exact sequence in the [AlphaFold Protein Structure Database](https://alphafold.ebi.ac.uk) (through
   [UniProt](https://www.uniprot.org)), falling back to [ESMFold](https://esmatlas.com) when there is no entry;
2. embeds the sequence with the [ESM-2 650M](https://github.com/facebookresearch/esm) protein language model (int8);
3. folds it five times with the PepFold network (one deterministic pass plus four Monte-Carlo-dropout samples) and ranks the models;
4. superposes, scores, validates and estimates per-residue uncertainty against the reference.

<br>

## Features

| Feature | Details |
| :--- | :--- |
| **In-browser inference** | ESM-2 650M (int8) and the PepFold network run on [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/): the folding network on WebGPU when available, ESM-2 on multi-threaded WebAssembly SIMD |
| **One-time setup page** | Downloads about 694 MB once into Cache Storage, with a live 3D folding animation of ubiquitin and an atom-level close-up of any clicked residue |
| **Reference structures** | Exact-sequence AlphaFold DB lookup (UniParc checksum → UniProt accession → AlphaFold DB API), else the public ESMFold API |
| **Ranked models** | Five models per job, ranked by 0.8 · pTM + 0.2 · mean pLDDT, with pTM and PAE estimated from the spread of the sampled models |
| **AlphaFold Server–style results** | [Mol\*](https://molstar.org) viewer (cartoon, surface, atoms, spacefill, putty), pLDDT / secondary structure / hydrophobicity colouring, PAE map, per-residue confidence track |
| **Compare, validate, uncertainty** | TM-score, Cα RMSD, GDT-TS / GDT-HA, per-residue deviation, distance-difference map, Ramachandran plot, clashes, geometry checks, model spread |
| **Workspaces** | Named job histories stored in IndexedDB; a demo workspace ships with example jobs |
| **Share links** | Short links (`#/s/<id>`, stored on [dpaste](https://dpaste.com) for 365 days) or permanent self-contained links that carry the whole result in the URL fragment |
| **Export** | PDB (pLDDT in the B-factor column) and an AlphaFold Server–style ZIP with every model, per-residue confidences, PAE and the reference |
| **14 curated examples** | From the 20-residue Trp-cage to T4 lysozyme (164 aa), each with its fold class and PDB link |

<br>

## Screenshots

| Home: examples and sequence input | One-time model setup |
| :---: | :---: |
| <img src="docs/readme/home.png" alt="PepFold home page" width="430"> | <img src="docs/readme/setup.png" alt="PepFold setup page" width="430"> |
| **Compare with the reference** | **Validation: Ramachandran and structure checks** |
| <img src="docs/readme/compare.png" alt="Comparison panel with TM-score, RMSD and GDT" width="430"> | <img src="docs/readme/validate.png" alt="Validation panel with Ramachandran plot" width="430"> |
| **Workspaces** | **About: method and accuracy** |
| <img src="docs/readme/workspaces.png" alt="Workspaces page" width="430"> | <img src="docs/readme/about.png" alt="About page" width="430"> |

<br>

## Tech stack

| Layer | Technology |
| :--- | :--- |
| **Languages** | Python 3.11, JavaScript (ES2022), HTML5, CSS3, Bash |
| **Deep learning** | [PyTorch](https://pytorch.org) 2.15, [einops](https://github.com/arogozhnikov/einops) 0.8, [NumPy](https://numpy.org) 2.4 |
| **Protein language model** | [fair-esm](https://github.com/facebookresearch/esm) 2.0: ESM-2 650M (`esm2_t33_650M_UR50D`, 1280-dimensional embeddings) |
| **Model export** | `torch.onnx.export` (opset 17), [ONNX](https://onnx.ai) 1.23, [ONNX Runtime](https://onnxruntime.ai) 1.32 dynamic int8 quantisation |
| **Browser runtime** | ONNX Runtime Web 1.31.1 (WebGPU and WebAssembly SIMD with threads), Cache Storage API, IndexedDB, cross-origin isolation (COOP / COEP) |
| **Front end** | Vanilla JavaScript, no framework; [Mol\*](https://molstar.org) and [3Dmol.js](https://3dmol.csb.pitt.edu) for 3D; Canvas 2D for every chart |
| **Typography** | Self-hosted Sora, Inter and JetBrains Mono (SIL Open Font License) |
| **Structure tools** | [gemmi](https://github.com/project-gemmi/gemmi) 0.7 (mmCIF), [tmtools](https://github.com/jvkersch/tmtools) 0.3 (TM-align), [PyDSSP](https://github.com/ShintaroMinami/PyDSSP) 0.9 |
| **Physics and design** | [OpenMM](https://openmm.org) 8.6 + [PDBFixer](https://github.com/openmm/pdbfixer) 1.12 (AMBER ff14SB relax), [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) |
| **Optional Python server** | [FastAPI](https://fastapi.tiangolo.com) 0.165, [Uvicorn](https://www.uvicorn.org) 0.54, [Pydantic](https://docs.pydantic.dev) 2.14; PBKDF2 password hashing |
| **Data sources** | [RCSB PDB](https://www.rcsb.org), [AlphaFold DB](https://alphafold.ebi.ac.uk), [ESM Atlas](https://esmatlas.com), [UniProt](https://www.uniprot.org), [ColabFold MMseqs2](https://github.com/sokrypton/ColabFold) |
| **Testing** | [pytest](https://pytest.org) 9.2 (14 unit tests), [Playwright](https://playwright.dev) 1.65 with headless Chrome |
| **Reporting** | Matplotlib 3.11, ReportLab 5.1 |
| **Training infrastructure** | Apple M2 (8 GB), Kaggle GPU launcher, PyTorch DDP trainer for multi-GPU VMs |
| **Hosting** | [Hugging Face static Space](https://huggingface.co/spaces/Swe-HF/pepfold) for the site, [Hugging Face model repository](https://huggingface.co/Swe-HF/pepfold-models) for the ONNX files |

About 6.5k lines of Python and 4.7k lines of JavaScript, HTML and CSS, not counting vendored libraries.
Server and training versions are pinned in [requirements.txt](requirements.txt).

<br>

## Architecture

```mermaid
flowchart LR
  subgraph Browser["Visitor's browser"]
    UI["PepFold UI<br/>vanilla JS · Mol* · 3Dmol.js"]
    API["mf-local.js<br/>answers every /api/* call"]
    CORE["mf-core.js<br/>TM-score · lDDT · DSSP · validation"]
    ORT["ONNX Runtime Web 1.31<br/>WebGPU · WASM SIMD threads"]
    IDB[("IndexedDB<br/>workspaces and jobs")]
    CS[("Cache Storage<br/>~694 MB of models")]
  end

  subgraph Ext["Public services"]
    HF["Hugging Face<br/>static Space + model repo"]
    UP["UniProt UniParc"]
    AF["AlphaFold DB"]
    ESM["ESMFold API"]
    DP["dpaste.com<br/>short share links"]
  end

  subgraph Offline["Offline Python pipeline"]
    PDB["RCSB PDB chains"] --> TR["PyTorch training"]
    TR --> EX["ONNX export<br/>+ int8 quantisation"]
    EX --> SITE["build_site.py"]
  end

  UI --> API
  API --> ORT
  API --> CORE
  API --> IDB
  ORT --> CS
  HF -. "site files and ONNX models (first visit)" .-> UI
  API --> UP --> AF
  API --> ESM
  API --> DP
  SITE -. uploaded to .-> HF
```

- **Two front ends from one code base.** [`web/static`](web/static) is the front end of the optional FastAPI server.
  [`scripts/build_site.py`](scripts/build_site.py) turns it into a static site in [`site/`](site), rewriting URLs and loading
  [`mf-local.js`](site/static/mf-local.js) first, which intercepts `fetch("/api/...")` and answers it inside the browser.
- **No inference server.** Sequences never leave the browser except for the reference lookups (UniProt, AlphaFold DB,
  ESMFold) and, if you choose to share, the short-link paste.
- **Cross-origin isolation.** The site is served with `Cross-Origin-Opener-Policy: same-origin` and
  `Cross-Origin-Embedder-Policy: credentialless`, which enables `SharedArrayBuffer` and multi-threaded WebAssembly.

<br>

## The model

| Component | Configuration |
| :--- | :--- |
| **Inputs** | One-hot sequence, ESM-2 650M per-residue embeddings (1280-d) and 16 attention-derived pair channels; relative position encoding (k = 32) |
| **Evoformer** | 4 blocks, c<sub>m</sub> = 64, c<sub>z</sub> = 64: MSA row attention with pair bias, MSA column attention, outer-product mean, triangle multiplication (outgoing / incoming), triangle attention (starting / ending node) |
| **Structure module** | 8 layers of Invariant Point Attention with shared weights, c<sub>s</sub> = 128, 8 heads, 4 query/key points, 8 value points; backbone frame updates for N, Cα, C, O plus a virtual Cβ |
| **Heads** | pLDDT (50 bins), distogram (64 bins), masked MSA |
| **Recycling** | 3 recycling iterations by default (0–6 selectable) |
| **Size** | 1,319,607 parameters (about 1.32 M, against roughly 93 M for AlphaFold 2); 5.9 MB as ONNX |
| **Confidence** | pLDDT from the trained head; pTM and PAE from the spread of the five sampled models |

Source: [`minifold/model/`](minifold/model) ([`evoformer.py`](minifold/model/evoformer.py), [`structure.py`](minifold/model/structure.py),
[`minifold.py`](minifold/model/minifold.py)) and the rigid-body maths in [`minifold/rigid.py`](minifold/rigid.py).

<br>

## Training

- **Losses** ([`minifold/loss.py`](minifold/loss.py)): FAPE clamped at 10 Å plus auxiliary FAPE, distogram, masked-MSA and pLDDT losses.
- **Optimiser** ([`scripts/train.py`](scripts/train.py)): Adam (learning rate 1e-3, ε = 1e-6), 500-step linear warm-up, then cosine decay to 5 % of the peak rate.
- **Data:** RCSB PDB chains, one per 30 % sequence-identity cluster, with a temporal split: training structures released before 2021, test chains released in 2022 or later with no ≥ 30 % identity homolog in the training data.
- **Features:** ESM-2 embeddings are precomputed and cached; MSAs (ColabFold MMseqs2) are supported but the served model runs in single-sequence mode.

| Stage | Data | Result |
| :--- | :--- | :--- |
| General pre-training | 4,000 PDB chains, 40–256 aa | 11,000 steps, about 23 h on an 8 GB Apple M2 |
| Small-protein fine-tune | 2,276 chains of 30–80 aa (X-ray + NMR) plus 979 general chains | 35,000 steps, about 19 h |
| ESM-2 650M upgrade (served model) | 6,162 chains | Best validation lDDT-Cα **0.713** at step 12,000 |

[`scripts/kaggle/`](scripts/kaggle) and [`scripts/cloud/`](scripts/cloud) hold launchers for free Kaggle GPUs and a
multi-GPU PyTorch DDP trainer for larger runs.

<br>

## In-browser inference

| Step | What happens |
| :--- | :--- |
| **First visit** | The setup page fetches the prediction engine (29.5 MB), ESM-2 650M int8 (652 MB), the PepFold network (5.9 MB) and its sampling variant (6.0 MB) and stores them in Cache Storage |
| **Embedding** | ESM-2 650M runs on multi-threaded WebAssembly SIMD, where its int8 weights are both fast and exact |
| **Folding** | The PepFold network runs on WebGPU when the device supports it, otherwise on WebAssembly; calls into the engine are serialised so jobs started during warm-up cannot collide |
| **Sampling** | Model 0 is deterministic; models 1–4 use a separate ONNX graph with Monte-Carlo dropout driven by a seed input |
| **Reference lookup** | Runs in parallel with folding, so the network and the AlphaFold DB / ESMFold request overlap |
| **Storage** | Jobs, workspaces and results are written to IndexedDB and never leave the browser |

**Measured on the live site** (Chrome on an Apple M2, fresh browser profile): the one-time model download finished in
**64 s**, and ubiquitin (76 residues, 5 models × 3 recycles) then completed in **8.5 s**. The top model matched the
AlphaFold DB structure at **TM-score 0.944** (Cα RMSD 0.87 Å, pTM 0.85), the same result as the local build.

The export script ([`scripts/export_onnx.py`](scripts/export_onnx.py)) checks every exported graph against PyTorch,
reporting the end-to-end Cα RMSD and pLDDT difference before the files are used.

<br>

## Analysis suite

All analysis runs client-side in [`mf-core.js`](site/static/mf-core.js) and [`analysis.js`](web/static/analysis.js), as
JavaScript ports of the Python implementations in [`minifold/`](minifold):

- **Superposition and scores:** Kabsch superposition, TM-score, Cα RMSD, GDT-TS, GDT-HA, lDDT-Cα, fraction within 2 Å.
- **Comparison:** per-residue Cα deviation after superposition and a superposition-free distance-difference map.
- **Validation:** Ramachandran regions (α-helix, β-sheet, polyproline II, left-handed α), backbone clashes, Cα–Cα distance,
  cis peptides and radius of gyration, each graded against a target range.
- **Secondary structure:** DSSP assignment with helix and strand counts on the sequence track.
- **Uncertainty:** per-residue spread across the five sampled models, plotted against pLDDT.
- **Linked views:** hovering or clicking a residue in any chart highlights it in the 3D viewer, and vice versa.

<br>

## Accuracy

Scored against experimental structures of PDB chains released in 2022 or later, with no ≥ 30 % identity homolog in the
training data. A prediction is correct when TM-score ≥ 0.5 (same fold).

| Method | Test set | Correct fold | Mean TM | Source |
| :--- | :--- | :---: | :---: | :--- |
| ESMFold (reference when AlphaFold DB has no entry) | 290 chains, 30–150 aa | **220 (76 %)** | 0.68 | [eval_site_pipeline.json](reports/eval_site_pipeline.json) |
| PepFold | 253 chains, 30–80 aa | **153 (60 %)** | 0.57 | [eval_site_pipeline.json](reports/eval_site_pipeline.json) |
| PepFold | 37 chains, 81–150 aa | **27 (73 %)** | 0.65 | [small-protein-report.md](reports/small-protein-report.md) |
| PepFold | 59 chains, 151–256 aa | **38 (64 %)** | 0.61 | [small-protein-report.md](reports/small-protein-report.md) |
| PepFold | 100 chains, 40–256 aa | **66 (66 %)** | 0.62 | [eval_long_small650.json](reports/eval_long_small650.json) |
| PepFold on genuinely new folds | 42 chains, 30–80 aa | 3 (7 %) | 0.27 | [eval_site_pipeline.json](reports/eval_site_pipeline.json) · [structural_filter.json](reports/structural_filter.json) |

- **Calibrated confidence:** pLDDT correlates with true lDDT-Cα at **Pearson r = 0.94** on 100 unseen chains.
- **Honest test set:** a TM-align audit of all 253 small test chains against all 9,263 training chains found only 42 with a
  genuinely new fold. PepFold gets 150 of the other 211 right; on the 42 new folds both PepFold (3) and ESMFold (4) mostly fail.
- AlphaFold DB matches are shown in the app when available but are not scored, because those models may have been trained on the test proteins.

Full write-up: [reports/small-protein-report.md](reports/small-protein-report.md).

<br>

## Testing

- **14 pytest unit tests** ([`tests/test_model.py`](tests/test_model.py)) covering quaternion and rigid-frame maths,
  FAPE SE(3) invariance, IPA invariance to global rigid motion, independence of the output from the input frame,
  padding masks, A3M parsing, feature shapes, and gradients reaching every parameter, including the ESM-2 inputs.
- **End-to-end browser checks** ([`scripts/test_site.py`](scripts/test_site.py)): Playwright with headless Chrome, including a
  real in-browser prediction of ubiquitin (76 aa).
- **Export parity checks** in [`scripts/export_onnx.py`](scripts/export_onnx.py) compare ONNX and PyTorch outputs.
- **Evaluation scripts** ([`scripts/evaluate.py`](scripts/evaluate.py), [`scripts/eval_site_pipeline.py`](scripts/eval_site_pipeline.py),
  [`scripts/structural_filter.py`](scripts/structural_filter.py)) produce every number in the accuracy table.

```sh
.venv/bin/python -m pytest -q tests
```

<br>

## Project structure

```text
minifold/            core package
  model/             Evoformer, Invariant Point Attention structure module, full network
  data/              features, MSA parsing, PDB loading
  loss.py            FAPE, distogram, masked MSA, pLDDT
  metrics.py         TM-score, RMSD, lDDT
  rigid.py           rigid-body frames and quaternions
  plm.py             ESM-2 feature extraction
  references.py      AlphaFold DB / ESMFold lookups
  analysis.py        validation, uncertainty, comparison
  relax.py, mpnn.py  OpenMM relax and ProteinMPNN design modules
web/                 optional FastAPI server and the shared front end (app.js, style.css, index.html)
site/                static build: in-browser back end (mf-local.js, mf-core.js), setup page, vendored runtimes
scripts/             dataset building, training, evaluation, ONNX export, site build, local server, Kaggle / cloud launchers
runs/                served checkpoints
reports/             evaluation results and the accuracy report
tests/               unit tests
docs/readme/         README images and logo
third_party/         ProteinMPNN (MIT): model code and the one weight file used
```

<br>

## Getting started

**Just use it:** open the [live demo](https://swe-hf-pepfold.static.hf.space). Nothing needs to be installed.

**Run it from source:**

> **Requirements:** macOS or Linux, Python 3.11, and Chrome or Edge for WebGPU.

**1. Install**

```sh
git clone https://github.com/Swe-9/PepFold.git && cd PepFold
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt onnx==1.23.2 onnxruntime==1.32.0
```

**2. Export the models and fetch the WebAssembly engine** (the ONNX files and the 29.5 MB engine are not stored in git)

```sh
.venv/bin/python scripts/export_onnx.py      # runs/small650/best.pt -> site/models/ (downloads ESM-2 650M on first use)
curl -L -o site/static/vendor/ort/ort-wasm-simd-threaded.jsep.wasm \
  https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort-wasm-simd-threaded.jsep.wasm
```

**3. Build and serve the static site**

```sh
.venv/bin/python scripts/build_site.py       # web/ -> site/
.venv/bin/python scripts/serve_site.py 8040  # serves site/ with cross-origin isolation headers
```

Open **http://127.0.0.1:8040**. On `localhost` the browser loads the models from `site/models/`; on any other host it
downloads them from the model repository set in `MODEL_BASE` in [`site/static/mf-local.js`](site/static/mf-local.js),
which is [Swe-HF/pepfold-models](https://huggingface.co/Swe-HF/pepfold-models).

**Publish your own copy:** upload `site/models/{meta.json, esm2_650m.int8.onnx, minifold_small650.onnx, minifold_small650_mc.onnx}`
to a Hugging Face model repository (card: [`deploy/huggingface/models-README.md`](deploy/huggingface/models-README.md)), point
`MODEL_BASE` at it, then upload everything in `site/` except `models/` to a static Space. [`site/README.md`](site/README.md) is
the Space card and sets the cross-origin isolation headers.

**Optional: the full Python server** ([`web/server.py`](web/server.py)) with accounts, public and private jobs, MSA search and full-atom PDBs:

```sh
.venv/bin/python web/server.py --port 8000
```

**Train and evaluate**

```sh
.venv/bin/python scripts/build_dataset.py --n-train 1500 --n-test 100
.venv/bin/python scripts/train.py --preset tiny --steps 20000 --out runs/tiny
.venv/bin/python scripts/evaluate.py --ckpt runs/small650/best.pt
```

<br>

## Limitations

- Single protein chains only; best between 30 and 150 residues (10–1000 accepted).
- The network predicts the backbone; side chains are template-built for display.
- No ligands, nucleic acids or complexes.
- Genuinely new folds are rarely predicted correctly (3 of 42 on the audit set); check the pLDDT colours.
- The browser version needs a recent desktop browser with about 2 GB of free memory.
- For education and research only, not for clinical or production decisions.

<br>

## Credits

| Work | Reference | Licence |
| :--- | :--- | :--- |
| AlphaFold 2 architecture | Jumper et al., [*Nature* 596, 583 (2021)](https://www.nature.com/articles/s41586-021-03819-2) | — |
| ESM-2 and ESMFold | Lin et al., [*Science* 379, 1123 (2023)](https://doi.org/10.1126/science.ade2574) · [code](https://github.com/facebookresearch/esm) | MIT |
| AlphaFold Protein Structure Database | [alphafold.ebi.ac.uk](https://alphafold.ebi.ac.uk) | CC BY 4.0 |
| Structures | [RCSB Protein Data Bank](https://www.rcsb.org) | CC0 |
| ColabFold MSA server | Mirdita et al., [*Nat. Methods* 19, 679 (2022)](https://www.nature.com/articles/s41592-022-01488-1) | MIT |
| ProteinMPNN | [github.com/dauparas/ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | MIT |
| Mol\* and 3Dmol.js | [molstar.org](https://molstar.org) · [3dmol.csb.pitt.edu](https://3dmol.csb.pitt.edu) | MIT · BSD |
| ONNX Runtime | [onnxruntime.ai](https://onnxruntime.ai) | MIT |
| Sora, Inter, JetBrains Mono | [Google Fonts](https://fonts.google.com) · [rsms.me/inter](https://rsms.me/inter/) · [jetbrains.com/mono](https://www.jetbrains.com/lp/mono/) | OFL 1.1 |

PepFold is an independent project and is not affiliated with Google DeepMind, EMBL-EBI or Meta.

<br>

## Author

<div align="center">

PepFold is designed and built by **Sweta Singh**.

[![LinkedIn](https://img.shields.io/badge/Connect_on_LinkedIn-0a66c2?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/sweta-singh-2956b1168/)

<sub>Copyright © 2026 Sweta Singh.</sub>

</div>

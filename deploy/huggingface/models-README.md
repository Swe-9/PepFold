---
license: mit
library_name: onnx
pipeline_tag: other
tags:
  - protein-structure-prediction
  - alphafold
  - esm2
  - onnx
  - onnxruntime-web
  - webgpu
  - bioinformatics
---

# PepFold ONNX models (in-browser inference)

The network files used by the [PepFold](https://huggingface.co/spaces/Swe-HF/pepfold) static website. Each visitor's browser
downloads them once, stores them in Cache Storage and runs them locally with ONNX Runtime Web (WebGPU or WebAssembly).

| File | Size | What it is |
| :--- | ---: | :--- |
| `esm2_650m.int8.onnx` | 652 MB | ESM-2 650M protein language model (Meta AI, MIT) with PepFold's feature head, dynamically quantised to int8. Input `tokens` [1, L+2] (ESM alphabet); outputs `single` [L, 1280] and `pair` [L, L, 16] |
| `minifold_small650.onnx` | 5.9 MB | The PepFold network (4 Evoformer blocks, 8-layer Invariant Point Attention structure module, 1.32 M parameters): one recycling iteration, deterministic |
| `minifold_small650_mc.onnx` | 6.0 MB | The same network with Monte-Carlo dropout driven by a `seed` input, used for the four sampled models |
| `meta.json` | 3 KB | Model configuration, ESM alphabet, recycling bins and ideal-geometry constants |

Recycling runs in JavaScript: the site calls the network once per iteration and feeds `m0`, `z` and `cb` back in.

- **Code and documentation:** [github.com/Swe-9/PepFold](https://github.com/Swe-9/PepFold)
- **Accuracy:** 60 % correct folds (TM-score ≥ 0.5) on 253 unseen PDB chains of 30–80 aa; pLDDT vs true lDDT-Cα Pearson r = 0.94 on 100 unseen chains.

Educational and research models, not AlphaFold and not for clinical use. Built by **Sweta Singh**
([LinkedIn](https://www.linkedin.com/in/sweta-singh-2956b1168/)).

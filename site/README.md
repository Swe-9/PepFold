---
title: PepFold
emoji: 🧪
colorFrom: green
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: AlphaFold 2-style protein folding in your browser
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# PepFold

An AlphaFold 2–style protein structure predictor built from scratch in PyTorch (Evoformer + Invariant Point Attention,
ESM-2 650M features), exported to ONNX and run **entirely in your browser** with ONNX Runtime Web (WebGPU or WebAssembly).

- The model files (about 664 MB) are downloaded once from
  [Swe-HF/pepfold-models](https://huggingface.co/Swe-HF/pepfold-models) and cached by your browser.
- Each job is checked against AlphaFold DB (exact sequence) or ESMFold, then compared, validated and scored.
- Workspaces and jobs stay in your browser; nothing is uploaded to a server.

Code and documentation: [github.com/Swe-9/PepFold](https://github.com/Swe-9/PepFold).
Built by **Sweta Singh** ([LinkedIn](https://www.linkedin.com/in/sweta-singh-2956b1168/)). Educational and research use only.

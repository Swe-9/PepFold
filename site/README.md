---
title: PepFold
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
short_description: AlphaFold-style protein folding in your browser
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# PepFold (runs in your browser)

A from-scratch AlphaFold-2-style predictor. Everything runs on the visitor's own computer with ONNX Runtime Web:
ESM-2 650M (int8) + the small-protein model for 30-80 aa, ESM-2 150M + the general model otherwise.
Model files (about 670 MB for 30-80 aa) are downloaded once from
[S128hj/minifold-models](https://huggingface.co/S128hj/minifold-models) and cached by the browser.
Jobs and accounts are stored in the visitor's browser only. Educational/research code, not AlphaFold.

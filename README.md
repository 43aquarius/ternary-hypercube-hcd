# Hypercube-Corner Sinks in Native 1.58-Bit Ternary LLMs

**Weight-Cloning Mechanism, Quantization Failure Modes, and Training-Free Low-Rank Decoupling**

- **Author:** Chang Tan (Dalian University of Technology)
- **Contact:** `aquars43@foxmail.com`
- **Target Venue:** *Neural Networks* (Preprint)
- **Manuscript:** [`paper/ternary_hypercube_hcd_nn.pdf`](paper/ternary_hypercube_hcd_nn.pdf) | [`paper/ternary_hypercube_hcd_nn.tex`](paper/ternary_hypercube_hcd_nn.tex)

## Overview

Post-training activation quantization (PTQ) for native 1.58-bit ternary LLMs ($W \in \{-\gamma, 0, +\gamma\}$) cannot fold per-channel scales (SmoothQuant) or orthogonal rotations (QuaRot/SpinQuant) into weights without breaking ternarity. Across a six-model mechanistic audit (3 native ternary LLMs vs. 3 dense FP16 controls), this repository provides the complete manuscript, reproducible Kaggle/PyTorch scripts, and verified JSON results establishing:

1. **Hypercube-Corner Sinks via Ternary Row Cloning:** Native ternary models (`BitNet-b1.58-2B-4T`, `Falcon-E-1B-Instruct`, `Falcon-E-3B-Instruct`) form early-layer ($L2\text{--}L7$) equal-amplitude hypercube-corner sinks across $k \approx 16\text{--}28$ coordinates driven by saturated, co-aligned cloned rows in `down_proj` ($20.0\times\text{--}31.4\times$ signed pairwise row cosine vs. near-zero in FP16 controls).
2. **Projection-Family Regime Bifurcation:** Residual-facing projections (`q/k/v/gate/up`) are low-rank and decouplable, whereas `down_proj` inputs are high-rank ($\text{erank } 296\text{--}459$), high-crest ($30.0\text{--}35.5$) spikes, and `o_proj` is degraded by Hadamard rotation.
3. **SmoothQuant Ternary-Folding Collapse:** Re-ternarizing SmoothQuant-scaled weights collapses perplexity to $234.7\text{--}405.4$ across all three ternary models.
4. **Training-Free $O(rd)$ Hypercube-Corner Decoupling (HCD) + Disjoint Validation Selection:** Preserves 100% ternary weights and per-token INT4 absmax kernels, runs $2.83\times\text{--}3.96\times$ faster than online block-Hadamard on NVIDIA Tesla T4, significantly beats INT4 ($+3.61\%$) and 4-axis splitting ($+1.96\%$) on `Falcon-E-1B` ($N=2{,}299$ zero-shot items, matching BF16), and resolves the `Falcon-E-3B` local-to-global mismatch via disjoint validation selection.

## Repository Structure

```text
.
├── paper/
│   ├── ternary_hypercube_hcd_nn.tex   # Self-contained LaTeX source (LuaLaTeX / PGFPlots)
│   └── ternary_hypercube_hcd_nn.pdf   # Compiled 12-page preprint PDF
├── scripts/
│   ├── probe-4e-ternary-hcd-w158a4.py                         # 3-model ternary mechanism & projection audit
│   ├── phase1a-ternary-hcd-wikitext-zs.py                     # W1.58A4.8 & full W1.58A4 benchmarks
│   ├── phase1b-fp16-controls-hcd.py                           # 3 FP16 control models audit & WT2
│   ├── phase2-output-aware-hcd.py                             # Output-aware local MSE vs residual SVD
│   ├── phase3-e2e-hcd-select-and-bench.py                     # Tesla T4 microbenchmark & E2E val selection
│   └── phase-4-ccf-b-baselines-diagnostic-and-large-n-zs.py   # External PTQ baselines, layer diag & N=2299 ZS
├── results/
│   ├── probe4e_hcd_w158a4.json
│   ├── phase1a_ternary_hcd_results.json
│   ├── phase1b_fp16_controls_results.json
│   ├── phase2_oahcd_results.json
│   ├── phase3_e2e_results.json
│   └── phase4_ccfb_results.json
├── LICENSE
└── README.md
```

## Reproducing Experiments

All scripts are self-contained Python/PyTorch scripts designed to run on a single 16 GB GPU (e.g., NVIDIA Tesla T4 on Kaggle):

```bash
pip install torch transformers accelerate datasets numpy
python scripts/phase3-e2e-hcd-select-and-bench.py
python scripts/phase-4-ccf-b-baselines-diagnostic-and-large-n-zs.py
```

To compile the manuscript locally:

```bash
cd paper
lualatex ternary_hypercube_hcd_nn.tex
lualatex ternary_hypercube_hcd_nn.tex
```

## Citation

```bibtex
@article{tan2026hypercube,
  title   = {Hypercube-Corner Sinks in Native 1.58-Bit Ternary LLMs: Weight-Cloning Mechanism, Quantization Failure Modes, and Training-Free Low-Rank Decoupling},
  author  = {Tan, Chang},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/43aquarius/ternary-hypercube-hcd}
}
```

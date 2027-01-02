# ReRF: Teacher-Guided Recovery of Rare-Finding Recognition in Pruned Medical Image Classifiers

Official PyTorch reference implementation of **ReRF** (*Teacher-Guided Recovery of Rare-Finding Recognition in Pruned Medical Image Classifiers*, submitted to *Biomedical Signal Processing and Control*).

**Authors:** Boheng Li, Bochao Yao, Ziyi Zhu, Jingwen Yao, Xueya Ren, Xueyu Liu\*, Rui Wang\* (\*Corresponding authors)  
**Affiliation:** Taiyuan University of Technology, Taiyuan 030024, China  
**Contact:** `liuxueyu@tyut.edu.cn`, `wangrui04@tyut.edu.cn`

## Overview

ReRF recovers multi-label rare-finding recognition after structured pruning in three offline stages, discarding the frozen teacher and any training-only adapters prior to deployment so that the exported compact network runs with zero inference overhead:

1. **Pivoted-QR Channel Pruning** (`rerf/pruning.py`): Ranks internal DenseLayer bottleneck channels via column-pivoted QR decomposition on patient-disjoint training activations and physically removes discarded channels while preserving concatenation interfaces.
2. **Sequential Feature Reconstruction** (`rerf/reconstruct.py`): Reconstructs surviving layers in forward network order using actual compressed-student inputs $X_S^{(l)}$ and frozen-teacher targets $Y_T^{(l)}$ via FP64 anchored ridge regression with dual-holdout MSE gating.
3. **Per-Label Knowledge Distillation** (`rerf/distill.py`): Jointly fine-tunes the compact student with positive-weighted binary cross-entropy and per-label Bernoulli distillation ($T=2$), plus an optional training-only linear feature and Gram alignment adapter for cross-architecture vision Transformer students (discarded before inference).
4. **Calibration and Paired Bootstrap Evaluation** (`rerf/metrics.py`): Fixes per-label decision thresholds at the 95th percentile of negative calibration scores and computes Tail Recall, macro AUROC, macro AUPRC, realized specificity, and 2,000-resample unit-level paired bootstrap 95% confidence intervals.

## Installation

```bash
pip install -r requirements.txt
```

## Quick Verification (Synthetic Smoke Test)

Verify the complete prune $\rightarrow$ reconstruct $\rightarrow$ distill $\rightarrow$ evaluate pipeline without downloading clinical datasets:

```bash
python scripts/run_rerf.py --smoke-test
```

## Repository Structure

```text
ReRF/
├── LICENSE
├── README.md
├── requirements.txt
├── rerf/
│   ├── __init__.py
│   ├── pruning.py       # Pivoted-QR selection & physical DenseLayer slicing
│   ├── reconstruct.py   # FP64 sequential anchored ridge & dual-holdout gating
│   ├── distill.py       # Per-label Bernoulli KD, positive-weighted BCE, ViT adapter
│   └── metrics.py       # 95%-spec calibration, Tail Recall, paired bootstrap CIs
└── scripts/
    └── run_rerf.py      # End-to-end CLI entrypoint & synthetic smoke test
```

## Clinical Benchmarks

Experiments evaluate ReRF across three public clinical X-ray datasets:
- **NIH ChestX-ray14** (14 thoracic labels, patient-level split; rare tail set: Edema, Fibrosis, Pneumonia, Hernia)
- **GRAZPEDWRI-DX** (4 pediatric wrist trauma labels, patient-level split; rare tail set: Osteopenia, Metal)
- **DENTEX** (4 panoramic dental labels, image-level split; rare tail set: Impacted, Periapical lesion)

All clinical radiographs must be obtained directly from their original providers under their respective licenses.

## Citation

If you find this repository helpful in your research, please cite:

```bibtex
@article{li2026rerf,
  title   = {Teacher-Guided Recovery of Rare-Finding Recognition in Pruned Medical Image Classifiers},
  author  = {Li, Boheng and Yao, Bochao and Zhu, Ziyi and Yao, Jingwen and Ren, Xueya and Liu, Xueyu and Wang, Rui},
  journal = {Biomedical Signal Processing and Control},
  year    = {2026}
}
```

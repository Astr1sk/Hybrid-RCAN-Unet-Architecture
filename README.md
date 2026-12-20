# SNR Enhancement in Low-Field MRI using a Hybrid RCAN-U-Net Architecture

Official PyTorch implementation of **Hybrid RCAN-U-Net**, a deep learning framework designed to enhance the Signal-to-Noise Ratio (SNR) of low-field MRI scans by suppressing Rician noise while preserving high-frequency anatomical detail.

[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C.svg?logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Overview

Low-field MRI systems (0.064 T – 0.3 T) offer significant advantages in cost, portability, and accessibility, but suffer from inherently low SNR and signal-dependent Rician noise. Classical filters (NLM, BM3D) often over-smooth fine structures, while standard CNNs either lack multi-scale context (RCAN) or treat all feature channels uniformly (U-Net).

**Hybrid RCAN-U-Net** bridges this gap by:
- **RCAN-Based Encoder:** Replaces standard double-convolution encoder blocks in U-Net with Residual Groups (RG) containing 3 Residual Channel Attention Blocks (RCABs) each, enabling channel-wise recalibration to suppress noise-dominated channels.
- **Multi-Scale U-Net Decoder:** Mirrors the 4-level encoder using $2 \times 2$ transposed convolutions and skip connections to preserve fine spatial detail across scales.
- **Hybrid Loss Function:** Combines **70% L1 loss** (robust to skewed Rician noise and intensity bias) with **30% SSIM loss** (preserving edges, contrast, and structural fidelity).

---

## Architecture

| Stage | Channels | Spatial Size (48×48 input) | Parameters (M) | GMACs |
| :--- | :---: | :---: | :---: | :---: |
| **Encoder 1** (RG, $N_{\text{rcab}}=3$) | 64 | $48 \times 48$ | 0.26 | 0.60 |
| **Encoder 2** (RG, $N_{\text{rcab}}=3$) | 128 | $24 \times 24$ | 1.11 | 0.64 |
| **Encoder 3** (RG, $N_{\text{rcab}}=3$) | 256 | $12 \times 12$ | 4.45 | 0.64 |
| **Encoder 4** (RG, $N_{\text{rcab}}=3$) | 512 | $6 \times 6$ | 17.80 | 0.64 |
| **Bottleneck** (RG, $N_{\text{rcab}}=3$) | 1024 | $3 \times 3$ | 80.62 | 0.72 |
| **Decoder 4–1** (UpConv + Concat + DoubleConv) | 512 → 64 | $3^2 \rightarrow 48^2$ | 12.20 | 1.10 |
| **Output Conv** ($1 \times 1$) | 1 | $48 \times 48$ | <0.01 | <0.01 |
| **Total** | — | — | **116.44 M** | **4.32** |

*Note: Because the network is fully convolutional, inference can be run on full slices (~123 GMACs for a $256 \times 256$ slice). Channel Attention uses a reduction ratio of $r = 16$ with no Batch Normalization inside RCABs to preserve absolute intensity information.*

---

## Datasets & Preprocessing

The model is trained and evaluated on T1-weighted brain MRI volumes from two public datasets (split **70% Train / 15% Val / 15% Test**):
1. **[IXI Dataset](https://brain-development.org/ixi-dataset/):** ~600 healthy subjects (1.5 T / 3 T), resampled to $1 \times 1 \times 1\text{ mm}^3$ via B-spline interpolation.
2. **MICCAI BraTS 2019:** 335 pre-operative glioma cases (T1-weighted), excluding axial slices with $<5\%$ foreground voxels.

### Preprocessing Pipeline
- **Normalization:** Each volume is normalized by the 99th percentile ($P_{99}$) of non-zero voxels and clipped to $[0, 1]$.
- **Rician Noise Simulation:** Low-field inputs are synthesized using:
  $$M = \sqrt{(s + n_1)^2 + n_2^2}, \quad n_1, n_2 \sim \mathcal{N}(0, \sigma^2), \quad \sigma \sim \mathcal{U}[0.05, 0.15]$$
- **Patch Extraction:** 16 non-overlapping $48 \times 48$ patches per axial slice (~530,000 patch pairs total).

---

## Quantitative Results

Evaluated on the combined IXI + BraTS 2019 test set under simulated Rician noise ($\sigma \in [0.05, 0.15]$):

| Method | PSNR (dB) | SSIM | $\Delta$PSNR (dB) |
| :--- | :---: | :---: | :---: |
| Noisy Input | 22.14 | 0.6821 | — |
| NLM | 27.91 | 0.8215 | +5.77 |
| BM3D | 28.73 | 0.8402 | +6.59 |
| DnCNN | 31.56 | 0.9187 | +9.42 |
| Standard U-Net | 33.12 | 0.9441 | +10.98 |
| RCAN | 33.67 | 0.9508 | +11.53 |
| **Hybrid RCAN-U-Net (Proposed)** | **34.86** | **0.9635** | **+12.72** |

### Ablation Study

| Configuration | PSNR (dB) | SSIM |
| :--- | :---: | :---: |
| U-Net + Plain Conv Encoder | 33.12 | 0.9441 |
| U-Net + RCAB Encoder (no RG skip) | 33.89 | 0.9531 |
| U-Net + RG Encoder (L1 loss only) | 34.21 | 0.9567 |
| **Full Model (RG Encoder + Hybrid L1-SSIM Loss)** | **34.86** | **0.9635** |

### Out-of-Range Noise Generalization
- **Low noise ($\sigma = 0.03$):** 36.91 dB PSNR
- **High noise ($\sigma = 0.20$):** 31.22 dB PSNR | 0.9213 SSIM

---

## Getting Started

### Prerequisites
- Python 3.8+
- PyTorch 2.1+
- CUDA-capable GPU (trained on NVIDIA A100 80GB)

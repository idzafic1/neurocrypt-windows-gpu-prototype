# NeuroCrypt: Project Setup and Training Guide

This repository contains a PyTorch implementation of the **NeuroCrypt** system: *Entropy-Constrained Neural Key Generation via Contrastive Learning and Fuzzy Extraction from Biometrics* (Sharma et al., IEEE Access 2025).

This guide walks you through setting up the environment, running validation tests, and executing the full paper-aligned training pipeline on a Windows machine with an NVIDIA GPU (e.g., RTX 3050).

## 1. Initial Setup (Windows 11)

To install dependencies and prepare your virtual environment, run the setup script. This script automatically detects your GPU and installs the correct CUDA 12.1 PyTorch wheels.

```powershell
.\setup_windows11_gpu.ps1
```

## 2. Quick Validation (5 Mins)

Before committing to a multi-hour training run, verify that your CUDA environment, model architecture, loss functions, and evaluation pipelines are fully functional.

This test runs for just 3-20 epochs on synthetically generated fingerprints:

```powershell
.\train_quick_test.ps1
```

If this completes successfully and generates evaluation outputs in the `outputs/` directory, your system is ready for full training.

## 3. Full Paper-Aligned Training

The master training script (`train_full_paper.ps1`) automatically applies the optimal hyperparameters published in the IEEE Access paper.

### Optimal Paper Parameters Used:
*   **Optimizer:** AdamW (Learning Rate: `1e-4`, Weight Decay: `1e-4`)
*   **Scheduler:** Cosine Annealing with Warm Restarts (Minimum LR: `1e-6`)
*   **Epochs:** 200
*   **Quantization:** Differentiable `tanh(α·(v−μ))` with temperature (α) annealing from `1.0` to `10.0` over the first 50 epochs.
*   **Loss Function ($L_{total}$ = $\lambda_1 L_{entropy} + \lambda_2 L_{rep} + \lambda_3 L_{cls}$):**
    *   $\lambda_{entropy}$ = `1.0`
    *   $\lambda_{supcon}$ = `1.0` (Contrastive component of $L_{rep}$)
    *   $\lambda_{triplet}$ = `0.5` (Triplet component of $L_{rep}$)
    *   $\lambda_{cls}$ = `0.5` (Classification Loss)
    *   $\lambda_{stability}$ = `0.5` (Intra-user consistency)
*   **Regularization:** Orthogonality Regularizer ($\lambda_{ortho}$ = `0.01`)
*   **Key & Embedding Size:** 256 bits / 256 dimensions

### Execution Commands

You can train on synthetically generated data or automatically download real-world face datasets.

**Option A: Train on Synthetic Fingerprint Data (No Download Needed)**
```powershell
.\train_full_paper.ps1 -Dataset synthetic -Epochs 200
```

**Option B: Train on Real Face Data (Labeled Faces in the Wild - LFW)**
This command automatically downloads the LFW dataset (~173MB) before training.
```powershell
.\train_full_paper.ps1 -Dataset lfw -Epochs 200
```

**Note on Batch Size & GPU VRAM:**
The paper specifies a batch size of `128`. However, `train_full_paper.ps1` defaults to a batch size of `64` to prevent Out-Of-Memory (OOM) errors on 4GB VRAM GPUs like the RTX 3050 Laptop GPU.

If you are using a GPU with 8GB+ VRAM, you can strictly adhere to the paper's batch size:
```powershell
.\train_full_paper.ps1 -Dataset lfw -Epochs 200 -BatchSize 128
```

## 4. Understanding Outputs

After training completes, the `outputs/` directory will contain your thesis-ready artifacts:

1.  **`neurocrypt_checkpoint.pt`:** The master trained checkpoint (**~6MB**). This is everything you need for deployment.
2.  **`eval_results_*.md`:** A Markdown table formatted precisely like Table 3 in the paper.
3.  **`roc_curve_*.png`:** Receiver Operating Characteristic (ROC) curve showing FAR vs. GAR.
4.  **`entropy_growth.png`:** Shannon/Min-entropy tracking across epochs (matching Paper Fig. 3).
5.  **`distance_dist_*.png`:** Genuine vs. Impostor Hamming distance distributions.

## 5. Deployment & Model Reuse

**You only need to train once.**

Once you generate `outputs/neurocrypt_checkpoint.pt`, you can copy that single 6MB file to *any* computer (even those without GPUs). You do not need to distribute the training data or retrain the model.

For instructions on loading the checkpoint in Python or deploying it as a Dockerized API service for Biometric Key Derivation (BKDF), please refer to:

*   [MODEL_REUSE_GUIDE.md](./MODEL_REUSE_GUIDE.md)
*   `server.py` and `Dockerfile`

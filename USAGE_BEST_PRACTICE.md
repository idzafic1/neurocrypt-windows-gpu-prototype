# NeuroCrypt Prototype: Best-Use Guide

Paper: Sharma et al., "NeuroCrypt: Entropy-Constrained Neural Key Generation via Contrastive
Learning and Fuzzy Extraction from Biometrics", IEEE Access, 2025.
DOI: 10.1109/ACCESS.2025.3628173

## Architecture Overview

```
Biometric Image → CNN Encoder → GAP → Embedding z ∈ R^256
                                          ↓
                           Key Projection Dφ(z) = Wd·z + bd (Eq. 2)
                                          ↓
                           Quantization: tanh(α·(v−μ)) → K ∈ {0,1}^256 (Eq. 3-4)
                                          ↓
                           Error-Correcting Codes (BCH) → Stable Key
                                          ↓
                           HKDF-SHA256 → AES-256 Cryptographic Key
```

**Loss function** (Eq. 8): `L_total = λ1·L_entropy + λ2·L_rep + λ3·L_cls`
- L_entropy: Shannon entropy maximization (per-bit uniformity)
- L_rep: Supervised contrastive + batch-hard triplet loss
- L_cls: Cross-entropy identity classification
- Plus: stability loss (intra-user consistency) + orthogonality regularizer

## 0) Quick Start on Windows 11

### Step 1: Setup environment
```powershell
.\setup_windows11_gpu.ps1
```

### Step 2: Quick validation (5 min, synthetic data)
```powershell
.\train_quick_test.ps1
```

### Step 3: Full paper-aligned training
```powershell
# Synthetic data (no download needed):
.\train_full_paper.ps1 -Dataset synthetic -Epochs 200

# Real face data (auto-downloads LFW, ~173MB):
.\train_full_paper.ps1 -Dataset lfw -Epochs 200

# Quick face data (auto-downloads AT&T, ~3MB):
.\train_full_paper.ps1 -Dataset att -Epochs 100
```

## 1) Downloading Real Datasets

```powershell
# LFW — 13K+ face images, similar to paper's FaceScrub
& .venv\Scripts\python.exe download_dataset.py --dataset lfw --output-dir datasets/lfw --min-images 5

# AT&T/ORL — 400 face images, 40 people (quick test)
& .venv\Scripts\python.exe download_dataset.py --dataset att --output-dir datasets/att
```

After downloading, train with:
```powershell
& .venv\Scripts\python.exe train.py --dataset folder --dataset-root datasets/lfw --grayscale --epochs 200
```

## 2) Paper-Aligned Training (Section V-B)

Exact settings from the paper:

```powershell
& .venv\Scripts\python.exe train.py `
    --dataset synthetic --grayscale `
    --num-users 48 --samples-per-user 14 `
    --epochs 200 --batch-size 64 `
    --backbone custom_cnn `
    --quantization-mode tanh_paper `
    --alpha-start 1.0 --alpha-end 10.0 --alpha-anneal-epochs 50 `
    --lr 1e-4 --scheduler cosine_restart --min-lr 1e-6 `
    --lambda-supcon 1.0 --lambda-triplet 0.5 `
    --lambda-entropy 1.0 --lambda-stability 0.5 `
    --lambda-cls 0.5 --lambda-ortho 0.01 `
    --supcon-temp 0.1 --triplet-margin 0.5 `
    --early-stopping --early-patience 15 `
    --output-dir outputs
```

### With pretrained backbone (when Internet/GPU available)

```powershell
& .venv\Scripts\python.exe train.py `
    --dataset folder --dataset-root datasets/lfw --grayscale `
    --epochs 200 --batch-size 48 `
    --backbone resnet18 --pretrained-backbone `
    --quantization-mode tanh_paper `
    --output-dir outputs
```

## 3) Evaluation — Thesis-Ready Results

```powershell
# Full evaluation with ROC curves, distance distributions, entropy plots
& .venv\Scripts\python.exe evaluate.py `
    --checkpoint outputs/neurocrypt_checkpoint.pt `
    --dataset synthetic --num-users 48 --samples-per-user 14 `
    --output-dir outputs
```

Generates:
- `eval_results_*.md` — Metrics table matching paper Table 3
- `roc_curve_*.png` — ROC curve matching paper Figure 6
- `distance_dist_*.png` — Genuine vs impostor distributions
- `entropy_growth.png` — Entropy over epochs matching paper Figure 3
- `fuzzy_extractor_results_*.json` — ECC key regeneration test

## 4) Crypto Demo with Regenerated Key

```powershell
& .venv\Scripts\python.exe crypto_demo.py `
    --checkpoint outputs/neurocrypt_checkpoint.pt `
    --dataset synthetic --ecc auto
```

- `--ecc auto`: prefers BCH if available.
- `--ecc bch`: strict BCH mode (fails if bchlib unavailable).
- `--ecc hamming`: fallback educational mode.

## 5) Auto-Tune + Long Training

```powershell
& .venv\Scripts\python.exe train.py `
    --dataset synthetic --grayscale `
    --num-users 48 --samples-per-user 14 `
    --auto-tune-trials 4 --auto-tune-epochs 6 `
    --final-epochs 26 `
    --early-stopping --early-patience 7 `
    --output-dir outputs
```

## 6) Paper Sweep (Multi-Seed Benchmark)

```powershell
.\run_paper_sweep.ps1 -Seeds "13,23,33"
.\run_final_best_benchmark.ps1 -Seeds "13,23,33"
```

## 7) Model Reuse — No Retraining Needed!

See **[MODEL_REUSE_GUIDE.md](MODEL_REUSE_GUIDE.md)** for full details.

Short version: after training once, just copy `outputs/neurocrypt_checkpoint.pt` (~6 MB)
to any machine. Load it in Python:

```python
ckpt = torch.load("outputs/neurocrypt_checkpoint.pt", map_location="cpu")
config = ModelConfig(**ckpt["config"])
model = NeuroCryptNet(config)
model.load_state_dict(ckpt["model_state"])
model.eval()
# Use model — no retraining!
```

## 8) How to Interpret Core Metrics

| Metric | Description | Target |
|--------|------------|--------|
| `stability` | Bit agreement for same-user pairs | ≥0.95 |
| `BER` | Bit error rate for same-user pairs | ≤5% |
| `FAR` | Impostor acceptance rate | ≤0.1% |
| `FRR` | Genuine rejection rate | ≤2% |
| `GAR` | Genuine acceptance rate (1 − FRR) | ≥98% |
| `EER` | Equal error rate (FAR = FRR) | ≤2% |
| `entropy` | Per-bit Shannon entropy | ≈1.0 |
| `min-entropy` | Per-bit min-entropy | ≈1.0 |

## 9) Cryptographic Caveats

- This is a research-grade prototype, not production-ready cryptographic infrastructure.
- BCH helper data and system parameters need formal leakage analysis before deployment.
- For production, add secure enclaves/HSM integration, side-channel analysis, and audited key lifecycle controls.

## 10) Paper vs Implementation Mapping

| Paper Element | Code Location |
|--------------|---------------|
| Eq. 2: v = Wd·z + bd | `model.py` → `NeuroCryptNet.key_head` |
| Eq. 3: K = sign(v − μ) | `model.py` → `hard_sign_quantize()` |
| Eq. 4: K̂ = tanh(α·(v−μ)) | `model.py` → `tanh_quantize()` |
| Eq. 5: L_entropy | `train.py` → `entropy_regularization()` |
| Eq. 6: L_rep | `train.py` → `supervised_contrastive_loss()` + `batch_hard_triplet_loss()` |
| Eq. 7: L_cls | `train.py` → `classification_loss()` |
| Eq. 8: L_total | `train.py` → `train_once()` loss computation |
| Section III-B-1: R_ortho | `model.py` → `NeuroCryptNet.orthogonality_loss()` |
| Section III-B-3: α annealing | `model.py` → `NeuroCryptNet.compute_alpha()` |
| Fuzzy Extractor | `keygen.py` → `FuzzyExtractorBCH` / `FuzzyExtractorHamming` |
| AES-256 Integration | `crypto_demo.py` |

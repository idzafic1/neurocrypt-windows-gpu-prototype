# NeuroCrypt Prototype: Best-Use Guide

This upgraded prototype now supports:
- stronger objectives: supervised contrastive + triplet + entropy + stability
- richer metrics: BER, GAR, FAR, FRR, EER, Shannon entropy, min-entropy
- stronger ECC path: BCH fuzzy extractor when bchlib is available (fallback: Hamming)
- dataset modes: synthetic and folder-based biometric datasets
- stronger backbones: custom_cnn, resnet18, resnet50, efficientnet_b0
- automatic hyperparameter search and best-run selection
- early stopping + LR scheduler + saved training curves
- one-click Windows GPU setup and repository publishing scripts

## 0) One-click scripts for Windows 11 laptop

1) Install Python 3.11 on Windows 11:

```powershell
.\install_python_windows11.ps1
```

2) Install modules into local venv (auto-selects GPU torch when available):

```powershell
.\install_modules_windows11.ps1
```

3) Setup environment (legacy all-in-one setup script):

```powershell
.\setup_windows11_gpu.ps1
```

4) Run tuning + long training + crypto verification:

```powershell
.\run_experiments.ps1
```

5) Run paper-guided multi-config sweep (multi-seed ranking):

```powershell
.\run_paper_sweep.ps1 -Seeds "13,23,33"
```

This generates unified ranking outputs:
- `outputs/sweep_summary.md`
- `outputs/sweep_summary.csv`
- `outputs/sweep_summary.json`

6) Run final long benchmark using the best sweep preset:

```powershell
.\run_final_best_benchmark.ps1 -Seeds "13,23,33"
```

This generates final consolidated benchmark files:
- `outputs/final_best_multiseed_summary.md`
- `outputs/final_best_multiseed_summary.csv`
- `outputs/final_best_multiseed_summary.json`

7) Publish to GitHub (after `gh auth login`):

```powershell
.\publish_github.ps1 -RepoName "neurocrypt-windows-gpu-prototype" -Visibility public -SkipOutputs
```

## 1) Recommended training presets

### A) Fast local baseline (CPU-safe)

```powershell
& "c:/Users/dzafi/OneDrive/Desktop/tmpIdea/.venv/Scripts/python.exe" "train.py" \
  --dataset synthetic --grayscale \
  --num-users 40 --samples-per-user 12 \
  --epochs 12 --batch-size 64 \
  --backbone custom_cnn \
  --output-dir outputs
```

### B) Stronger representation learning (if internet/GPU available)

```powershell
& "c:/Users/dzafi/OneDrive/Desktop/tmpIdea/.venv/Scripts/python.exe" "train.py" \
  --dataset synthetic --grayscale \
  --num-users 60 --samples-per-user 14 \
  --epochs 20 --batch-size 64 \
  --backbone resnet18 --pretrained-backbone \
  --embedding-dim 512 \
  --lambda-supcon 1.2 --lambda-triplet 0.7 --lambda-entropy 0.8 --lambda-stability 1.1 \
  --output-dir outputs
```

### C) Real folder dataset (FaceScrub-like)

Folder structure:
- dataset_root/person_A/*.jpg
- dataset_root/person_B/*.jpg
- ...

```powershell
& "c:/Users/dzafi/OneDrive/Desktop/tmpIdea/.venv/Scripts/python.exe" "train.py" \
  --dataset folder --dataset-root "C:/path/to/biometric_dataset" \
  --grayscale \
  --epochs 18 --batch-size 48 \
  --backbone resnet18 --pretrained-backbone \
  --output-dir outputs
```

## 2) Crypto demo with regenerated key

```powershell
& "c:/Users/dzafi/OneDrive/Desktop/tmpIdea/.venv/Scripts/python.exe" "crypto_demo.py" \
  --checkpoint "outputs/neurocrypt_checkpoint.pt" \
  --dataset synthetic --num-users 40 --samples-per-user 12 \
  --ecc auto
```

- `--ecc auto`: prefers BCH if available.
- `--ecc bch`: strict BCH mode (fails if bchlib unavailable).
- `--ecc hamming`: fallback educational mode.

## 3) Auto-tune + long training (recommended)

This mode runs multiple short tuning trials, picks the best config using an objective
that combines EER/FAR/FRR and entropy quality, then runs a longer training with early stopping.

```powershell
& "c:/Users/dzafi/OneDrive/Desktop/tmpIdea/.venv/Scripts/python.exe" "train.py" \
  --dataset synthetic --grayscale \
  --num-users 48 --samples-per-user 14 \
  --backbone custom_cnn \
  --auto-tune-trials 4 --auto-tune-epochs 6 \
  --final-epochs 26 \
  --early-stopping --early-patience 7 \
  --output-dir outputs
```

Generated artifacts to track overfitting:
- `outputs/neurocrypt_best_tuned_history.csv`
- `outputs/neurocrypt_best_tuned_history.json`
- `outputs/neurocrypt_best_tuned_curves.png`
- `outputs/training_summary.json`

If you see validation EER/FAR flattening while train loss keeps dropping, stop or reduce capacity.
Early stopping does this automatically using the selection objective.

## 4) How to interpret core metrics

- `stability`: bit agreement for same-user pairs (higher is better)
- `BER`: bit error rate for same-user pairs (lower is better)
- `FAR`: impostor acceptance rate at chosen threshold (lower is better)
- `FRR`: genuine rejection rate at chosen threshold (lower is better)
- `GAR`: genuine acceptance rate = 1 - FRR (higher is better)
- `EER`: equal-error-rate estimate from threshold sweep (lower is better)
- `entropy`: average per-bit Shannon entropy (target near 1.0)
- `minH`: average per-bit min-entropy (target near 1.0)

## 5) Cryptographic caveats

- This is a research-grade prototype, not production-ready cryptographic infrastructure.
- BCH helper data and system parameters need formal leakage analysis before deployment.
- For production, add secure enclaves/HSM integration, side-channel analysis, and audited key lifecycle controls.

## 6) Recommended next improvements

1. Identity-disjoint train/val/test protocol with official biometric benchmarks.
2. Stronger anti-spoof and adversarial training (PGD + liveness model).
3. Threshold calibration per deployment target FAR/FRR policy.
4. Formal helper-data privacy bound and information leakage report.

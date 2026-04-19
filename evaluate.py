"""
NeuroCrypt — Standalone evaluation and thesis-ready results generator.

Loads a trained checkpoint and produces:
  - Full metrics table (matching paper Table 3 format)
  - ROC curve (matching paper Figure 6)
  - Entropy growth over epochs (matching paper Figure 3)
  - Confusion-matrix style analysis
  - JSON/CSV/Markdown results for thesis

Usage:
    python evaluate.py --checkpoint outputs/neurocrypt_checkpoint.pt
    python evaluate.py --checkpoint outputs/neurocrypt_checkpoint.pt --dataset folder --dataset-root datasets/lfw
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from keygen import (
    FuzzyExtractorConfig,
    build_best_fuzzy_extractor,
    hamming_distance,
    key_entropy_bits,
    key_min_entropy_bits,
)
from model import ModelConfig, NeuroCryptNet
from train import FolderBiometricDataset, SyntheticFingerprintDataset, split_train_eval

try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except Exception:
    plt = None
    MATPLOTLIB_AVAILABLE = False


def load_model(ckpt_path: Path, device: torch.device) -> Tuple[NeuroCryptNet, dict]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ModelConfig(**ckpt["config"])
    model = NeuroCryptNet(config).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def extract_all_keys(
    model: NeuroCryptNet,
    loader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract binary keys from all samples. Returns (keys_a, keys_b, labels)."""
    keys_a, keys_b, labels_all = [], [], []
    with torch.no_grad():
        for view_a, view_b, labels in loader:
            out_a = model(view_a.to(device))
            out_b = model(view_b.to(device))
            keys_a.append((out_a["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8))
            keys_b.append((out_b["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8))
            labels_all.append(labels.numpy())
    return np.concatenate(keys_a), np.concatenate(keys_b), np.concatenate(labels_all)


def compute_full_metrics(
    keys_a: np.ndarray,
    keys_b: np.ndarray,
    labels: np.ndarray,
    max_impostor_pairs: int = 5000,
) -> Dict:
    """Compute all paper metrics."""
    n = keys_a.shape[0]
    k = keys_a.shape[1]

    # Genuine distances (same-user, two views)
    genuine_dist = np.array(
        [hamming_distance(keys_a[i], keys_b[i]) / k for i in range(n)],
        dtype=np.float32,
    )

    # Impostor distances (different-user pairs)
    rng = np.random.default_rng(42)
    impostor_dist_list = []
    attempts = 0
    while len(impostor_dist_list) < max_impostor_pairs and attempts < max_impostor_pairs * 30:
        i, j = rng.choice(n, size=2, replace=False)
        attempts += 1
        if labels[i] == labels[j]:
            continue
        impostor_dist_list.append(hamming_distance(keys_a[i], keys_b[j]) / k)
    impostor_dist = np.array(impostor_dist_list, dtype=np.float32)

    # Core metrics
    ber = float(genuine_dist.mean())
    stability = float(1.0 - ber)
    entropy = key_entropy_bits(keys_a)
    min_entropy = key_min_entropy_bits(keys_a)
    total_entropy_bits = entropy * k  # Paper reports total entropy in bits

    # Sweep thresholds for ROC
    thresholds = np.linspace(0.0, 0.6, 1000)
    fars, frrs, gars = [], [], []
    for thr in thresholds:
        far = float(np.mean(impostor_dist <= thr)) if len(impostor_dist) else 1.0
        frr = float(np.mean(genuine_dist > thr)) if len(genuine_dist) else 1.0
        fars.append(far)
        frrs.append(frr)
        gars.append(1.0 - frr)

    # EER
    best_gap = 1.0
    eer = 1.0
    eer_thr = 0.0
    for i, thr in enumerate(thresholds):
        gap = abs(fars[i] - frrs[i])
        if gap < best_gap:
            best_gap = gap
            eer = 0.5 * (fars[i] + frrs[i])
            eer_thr = float(thr)

    # GAR at specific FAR targets
    gar_at_far_001 = 0.0
    gar_at_far_01 = 0.0
    for i in range(len(thresholds)):
        if fars[i] <= 0.001:
            gar_at_far_001 = max(gar_at_far_001, gars[i])
        if fars[i] <= 0.01:
            gar_at_far_01 = max(gar_at_far_01, gars[i])

    return {
        "ber_pct": ber * 100,
        "stability": stability,
        "entropy_per_bit": entropy,
        "min_entropy_per_bit": min_entropy,
        "total_entropy_bits": total_entropy_bits,
        "eer_pct": eer * 100,
        "eer_threshold": eer_thr,
        "gar_at_far_0.1%": gar_at_far_001 * 100,
        "gar_at_far_1%": gar_at_far_01 * 100,
        "key_bits": k,
        "num_samples": n,
        "num_genuine_pairs": len(genuine_dist),
        "num_impostor_pairs": len(impostor_dist),
        # For plotting
        "_thresholds": thresholds.tolist(),
        "_fars": fars,
        "_frrs": frrs,
        "_gars": gars,
        "_genuine_dist": genuine_dist.tolist(),
        "_impostor_dist": impostor_dist.tolist(),
    }


def save_results_table(metrics: Dict, output_dir: Path, dataset_name: str) -> None:
    """Save paper-style results table (matching Table 3 format)."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Markdown table
    md_lines = [
        f"# NeuroCrypt Evaluation Results — {dataset_name}",
        "",
        "## Performance Metrics (Paper Table 3 Format)",
        "",
        "| Metric | Value |",
        "|--------|------:|",
        f"| BER (%) | {metrics['ber_pct']:.2f} |",
        f"| Key Stability | {metrics['stability']:.4f} |",
        f"| Shannon Entropy (bits/bit) | {metrics['entropy_per_bit']:.4f} |",
        f"| Min-Entropy (bits/bit) | {metrics['min_entropy_per_bit']:.4f} |",
        f"| Total Entropy (bits) | {metrics['total_entropy_bits']:.1f} / {metrics['key_bits']} |",
        f"| EER (%) | {metrics['eer_pct']:.2f} |",
        f"| EER Threshold | {metrics['eer_threshold']:.4f} |",
        f"| GAR @ FAR=0.1% (%) | {metrics['gar_at_far_0.1%']:.1f} |",
        f"| GAR @ FAR=1.0% (%) | {metrics['gar_at_far_1%']:.1f} |",
        "",
        f"*Evaluated on {metrics['num_samples']} samples, "
        f"{metrics['num_genuine_pairs']} genuine pairs, "
        f"{metrics['num_impostor_pairs']} impostor pairs.*",
    ]

    md_path = output_dir / f"eval_results_{dataset_name}.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    # JSON
    json_path = output_dir / f"eval_results_{dataset_name}.json"
    safe_metrics = {k: v for k, v in metrics.items() if not k.startswith("_")}
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(safe_metrics, f, indent=2)

    # CSV
    csv_path = output_dir / f"eval_results_{dataset_name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in safe_metrics.items():
            writer.writerow([k, v])

    print(f"Saved: {md_path}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


def plot_roc_curve(metrics: Dict, output_dir: Path, dataset_name: str) -> None:
    """Generate ROC curve matching paper Figure 6."""
    if not MATPLOTLIB_AVAILABLE:
        print("[Plot] matplotlib not available; skipping ROC curve.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    fars = metrics["_fars"]
    gars = metrics["_gars"]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fars, gars, color="#005f73", linewidth=2.0, label=f"NeuroCrypt (EER={metrics['eer_pct']:.2f}%)")
    ax.set_xlabel("False Acceptance Rate (FAR)", fontsize=12)
    ax.set_ylabel("Genuine Acceptance Rate (GAR)", fontsize=12)
    ax.set_title(f"ROC Curve — {dataset_name}", fontsize=14)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    path = output_dir / f"roc_curve_{dataset_name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved ROC curve: {path}")


def plot_distance_distributions(metrics: Dict, output_dir: Path, dataset_name: str) -> None:
    """Plot genuine vs impostor Hamming distance distributions."""
    if not MATPLOTLIB_AVAILABLE:
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    genuine = np.array(metrics["_genuine_dist"])
    impostor = np.array(metrics["_impostor_dist"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(genuine, bins=50, alpha=0.7, color="#0a9396", label="Genuine (same user)", density=True)
    ax.hist(impostor, bins=50, alpha=0.7, color="#bb3e03", label="Impostor (different user)", density=True)
    ax.axvline(metrics["eer_threshold"], color="#001219", linestyle="--", label=f"EER threshold={metrics['eer_threshold']:.3f}")
    ax.set_xlabel("Normalized Hamming Distance", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(f"Key Distance Distributions — {dataset_name}", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    path = output_dir / f"distance_dist_{dataset_name}.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved distance distributions: {path}")


def plot_entropy_from_history(history_path: Path, output_dir: Path) -> None:
    """Plot entropy growth over epochs (Paper Figure 3)."""
    if not MATPLOTLIB_AVAILABLE or not history_path.exists():
        return

    with history_path.open("r", encoding="utf-8") as f:
        history = json.load(f)

    if not history:
        return

    epochs = [h["epoch"] for h in history]
    entropy = [h.get("bit_entropy", 0) for h in history]
    min_ent = [h.get("min_entropy", 0) for h in history]
    alpha = [h.get("alpha", 1.0) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, entropy, color="#0a9396", linewidth=2, label="Shannon Entropy")
    ax1.plot(epochs, min_ent, color="#94d2bd", linewidth=2, label="Min-Entropy")
    ax1.axhline(1.0, linestyle="--", color="#001219", alpha=0.5, label="Ideal (1.0)")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Entropy (bits/bit)", fontsize=12)
    ax1.set_title("Entropy Growth Over Epochs (Paper Fig. 3)", fontsize=13)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, alpha, color="#bb3e03", linewidth=2)
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Temperature α", fontsize=12)
    ax2.set_title("Quantization Temperature Annealing", fontsize=13)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = output_dir / "entropy_growth.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved entropy growth plot: {path}")


def test_fuzzy_extractor(
    model: NeuroCryptNet,
    dataset,
    device: torch.device,
    num_tests: int = 20,
) -> Dict:
    """Test fuzzy extractor key regeneration success rate."""
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    extractor = build_best_fuzzy_extractor(
        FuzzyExtractorConfig(key_bits=model.config.key_bits),
        prefer_bch=True,
    )

    successes = 0
    failures = 0
    corrections = []

    model.eval()
    tested = 0
    with torch.no_grad():
        for view_a, view_b, _ in loader:
            if tested >= num_tests:
                break
            out_a = model(view_a.to(device))
            out_b = model(view_b.to(device))

            bits_a = (out_a["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8).squeeze(0)
            bits_b = (out_b["prob_bits"].cpu().numpy() >= 0.5).astype(np.uint8).squeeze(0)

            key, helper = extractor.gen(bits_a)
            ok, regen_key, corrected = extractor.rep(bits_b, helper)

            if ok and key == regen_key:
                successes += 1
                corrections.append(corrected)
            else:
                failures += 1
            tested += 1

    return {
        "tests": tested,
        "successes": successes,
        "failures": failures,
        "success_rate_pct": (successes / max(1, tested)) * 100,
        "mean_corrections": float(np.mean(corrections)) if corrections else 0.0,
        "ecc_backend": extractor.__class__.__name__,
    }


def run_evaluation(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(args.checkpoint)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    print("=" * 80)
    print("NeuroCrypt — Full Evaluation Pipeline")
    print("=" * 80)

    model, ckpt = load_model(ckpt_path, device)
    print(f"Loaded checkpoint: {ckpt_path}")
    print(f"Best epoch: {ckpt.get('best_epoch', '?')}")
    print(f"Config: key_bits={model.config.key_bits}, embedding_dim={model.config.embedding_dim}")
    print(f"Quantization: {model.config.quantization_mode}")

    # Build dataset
    if args.dataset == "folder":
        dataset = FolderBiometricDataset(
            root=args.dataset_root,
            image_size=model.config.image_size,
            grayscale=args.grayscale,
            noise_std=args.noise_std,
        )
    else:
        dataset = SyntheticFingerprintDataset(
            num_users=args.num_users,
            samples_per_user=args.samples_per_user,
            image_size=model.config.image_size,
            noise_std=args.noise_std,
        )

    dataset_name = args.dataset if args.dataset == "synthetic" else Path(args.dataset_root).name

    from torch.utils.data import DataLoader
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Extract all keys
    print(f"\nExtracting keys from {len(dataset)} samples...")
    keys_a, keys_b, labels = extract_all_keys(model, loader, device)

    # Compute metrics
    print("Computing full metrics...")
    metrics = compute_full_metrics(keys_a, keys_b, labels, max_impostor_pairs=args.impostor_pairs)

    # Print results
    print("\n" + "=" * 60)
    print("RESULTS (Paper Table 3 Format)")
    print("=" * 60)
    print(f"  BER:                {metrics['ber_pct']:.2f}%")
    print(f"  Key Stability:      {metrics['stability']:.4f}")
    print(f"  Shannon Entropy:    {metrics['entropy_per_bit']:.4f} bits/bit")
    print(f"  Min-Entropy:        {metrics['min_entropy_per_bit']:.4f} bits/bit")
    print(f"  Total Entropy:      {metrics['total_entropy_bits']:.1f} / {metrics['key_bits']} bits")
    print(f"  EER:                {metrics['eer_pct']:.2f}%")
    print(f"  GAR @ FAR=0.1%:    {metrics['gar_at_far_0.1%']:.1f}%")
    print(f"  GAR @ FAR=1.0%:    {metrics['gar_at_far_1%']:.1f}%")

    output_dir = Path(args.output_dir)

    # Save results
    save_results_table(metrics, output_dir, dataset_name)
    plot_roc_curve(metrics, output_dir, dataset_name)
    plot_distance_distributions(metrics, output_dir, dataset_name)

    # Entropy growth from history
    history_candidates = list(Path(args.output_dir).glob("*_history.json"))
    if history_candidates:
        plot_entropy_from_history(history_candidates[0], output_dir)

    # Fuzzy extractor test
    print("\nTesting fuzzy extractor key regeneration...")
    fe_results = test_fuzzy_extractor(model, dataset, device, num_tests=min(50, len(dataset)))
    print(f"  ECC Backend:      {fe_results['ecc_backend']}")
    print(f"  Success Rate:     {fe_results['success_rate_pct']:.1f}% ({fe_results['successes']}/{fe_results['tests']})")
    print(f"  Mean Corrections: {fe_results['mean_corrections']:.1f}")

    # Save FE results
    fe_path = output_dir / f"fuzzy_extractor_results_{dataset_name}.json"
    with fe_path.open("w", encoding="utf-8") as f:
        json.dump(fe_results, f, indent=2)

    print(f"\nAll evaluation artifacts saved to: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NeuroCrypt evaluation and thesis results generator")
    parser.add_argument("--checkpoint", type=str, default="outputs/neurocrypt_checkpoint.pt")
    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "folder"])
    parser.add_argument("--dataset-root", type=str, default="")
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--num-users", type=int, default=40)
    parser.add_argument("--samples-per-user", type=int, default=12)
    parser.add_argument("--noise-std", type=float, default=0.08)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--impostor-pairs", type=int, default=5000)
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


if __name__ == "__main__":
    run_evaluation(parse_args())

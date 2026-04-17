import argparse
import json
import statistics
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class SweepPreset:
    name: str
    description: str
    params: Dict[str, str]


def default_presets() -> List[SweepPreset]:
    """
    Paper-guided presets:
    - Uses reported Adam, low LR (1e-4), cosine schedule, long training, and
      entropy/contrastive emphasis from the NeuroCrypt paper text.
    """
    return [
        SweepPreset(
            name="paper_strict_200ep",
            description="Paper-style: LR 1e-4, batch 128, cosine restarts, temp anneal 1->10, entropy+contrastive weights.",
            params={
                "lr": "1e-4",
                "batch-size": "128",
                "epochs": "200",
                "scheduler": "cosine_restart",
                "min-lr": "1e-6",
                "temperature": "1.0",
                "temperature-end": "10.0",
                "temp-anneal-epochs": "50",
                "lambda-supcon": "1.0",
                "lambda-entropy": "1.0",
                "lambda-stability": "0.5",
                "lambda-triplet": "0.5",
                "supcon-temp": "0.1",
                "triplet-margin": "0.5",
            },
        ),
        SweepPreset(
            name="paper_100ep_batch64",
            description="Alternative config mentioned in paper experimental section: 100 epochs, batch 64.",
            params={
                "lr": "1e-4",
                "batch-size": "64",
                "epochs": "100",
                "scheduler": "cosine_restart",
                "min-lr": "1e-6",
                "temperature": "1.0",
                "temperature-end": "10.0",
                "temp-anneal-epochs": "50",
                "lambda-supcon": "1.0",
                "lambda-entropy": "1.0",
                "lambda-stability": "0.5",
                "lambda-triplet": "0.5",
                "supcon-temp": "0.1",
                "triplet-margin": "0.5",
            },
        ),
        SweepPreset(
            name="high_entropy_bias",
            description="Entropy-prioritized variant for stronger unpredictability under noise.",
            params={
                "lr": "6e-4",
                "batch-size": "96",
                "epochs": "140",
                "scheduler": "cosine_restart",
                "min-lr": "1e-6",
                "temperature": "1.0",
                "temperature-end": "10.0",
                "temp-anneal-epochs": "60",
                "lambda-supcon": "1.0",
                "lambda-entropy": "1.2",
                "lambda-stability": "0.6",
                "lambda-triplet": "0.4",
                "supcon-temp": "0.07",
                "triplet-margin": "0.5",
            },
        ),
        SweepPreset(
            name="robust_noise_focus",
            description="Reproducibility-prioritized variant for noisy captures.",
            params={
                "lr": "8e-4",
                "batch-size": "96",
                "epochs": "140",
                "scheduler": "cosine_restart",
                "min-lr": "1e-6",
                "temperature": "1.0",
                "temperature-end": "8.0",
                "temp-anneal-epochs": "40",
                "lambda-supcon": "1.1",
                "lambda-entropy": "0.9",
                "lambda-stability": "0.9",
                "lambda-triplet": "0.4",
                "supcon-temp": "0.07",
                "triplet-margin": "0.7",
            },
        ),
    ]


def run_training(
    python_exe: str,
    base_args: argparse.Namespace,
    preset: SweepPreset,
    seed: int,
    output_dir: Path,
) -> Dict:
    run_name = f"sweep_{preset.name}_s{seed}"

    effective_params = dict(preset.params)
    base_epochs = int(effective_params.get("epochs", "100"))
    scaled_epochs = max(2, int(round(base_epochs * base_args.epoch_scale)))
    if base_args.max_epochs > 0:
        scaled_epochs = min(scaled_epochs, base_args.max_epochs)
    effective_params["epochs"] = str(scaled_epochs)

    cmd = [
        python_exe,
        "train.py",
        "--run-name",
        run_name,
        "--output-dir",
        str(output_dir),
        "--seed",
        str(seed),
        "--dataset",
        base_args.dataset,
        "--backbone",
        base_args.backbone,
        "--eval-ratio",
        str(base_args.eval_ratio),
        "--noise-std",
        str(base_args.noise_std),
        "--key-bits",
        str(base_args.key_bits),
        "--embedding-dim",
        str(base_args.embedding_dim),
        "--dropout",
        str(base_args.dropout),
        "--accept-threshold",
        str(base_args.accept_threshold),
        "--eval-impostor-pairs",
        str(base_args.eval_impostor_pairs),
        "--target-entropy",
        str(base_args.target_entropy),
        "--objective-entropy-weight",
        str(base_args.objective_entropy_weight),
        "--early-stopping",
        "--early-patience",
        str(base_args.early_patience),
        "--skip-default-checkpoint",
    ]

    if base_args.dataset == "folder":
        cmd.extend(["--dataset-root", base_args.dataset_root])
    else:
        cmd.extend(["--num-users", str(base_args.num_users), "--samples-per-user", str(base_args.samples_per_user)])

    if base_args.grayscale:
        cmd.append("--grayscale")
    if base_args.pretrained_backbone:
        cmd.append("--pretrained-backbone")

    for k, v in effective_params.items():
        cmd.extend([f"--{k}", str(v)])

    print("=" * 100)
    print(f"Running preset={preset.name}, seed={seed}")
    print("Command:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    hist_path = output_dir / f"{run_name}_history.json"
    if not hist_path.exists():
        raise FileNotFoundError(f"Expected history file missing: {hist_path}")

    with hist_path.open("r", encoding="utf-8") as f:
        history = json.load(f)

    best_row = min(history, key=lambda x: x["objective"])
    return {
        "run_name": run_name,
        "preset": preset.name,
        "description": preset.description,
        "seed": seed,
        "best_row": best_row,
        "params": effective_params,
        "original_params": preset.params,
    }


def summarize(results: List[Dict], target_entropy: float) -> List[Dict]:
    grouped: Dict[str, List[Dict]] = {}
    for r in results:
        grouped.setdefault(r["preset"], []).append(r)

    summary = []
    for preset, runs in grouped.items():
        def collect(metric: str) -> List[float]:
            return [float(x["best_row"][metric]) for x in runs]

        eer_vals = collect("eer")
        far_vals = collect("far")
        frr_vals = collect("frr")
        ber_vals = collect("ber")
        entropy_vals = collect("bit_entropy")
        minh_vals = collect("min_entropy")
        stability_vals = collect("key_stability")

        mean_eer = statistics.mean(eer_vals)
        mean_far = statistics.mean(far_vals)
        mean_frr = statistics.mean(frr_vals)
        mean_entropy = statistics.mean(entropy_vals)

        entropy_gap = max(0.0, target_entropy - mean_entropy)
        ranking_score = mean_eer + 0.25 * mean_far + 0.15 * mean_frr + 0.25 * entropy_gap + 0.1 * statistics.mean(ber_vals)

        summary.append(
            {
                "preset": preset,
                "description": runs[0]["description"],
                "seeds": [x["seed"] for x in runs],
                "runs": len(runs),
                "params": runs[0]["params"],
                "mean_eer": mean_eer,
                "std_eer": statistics.pstdev(eer_vals) if len(eer_vals) > 1 else 0.0,
                "mean_far": mean_far,
                "mean_frr": mean_frr,
                "mean_ber": statistics.mean(ber_vals),
                "mean_entropy": mean_entropy,
                "mean_min_entropy": statistics.mean(minh_vals),
                "mean_stability": statistics.mean(stability_vals),
                "ranking_score": ranking_score,
            }
        )

    summary.sort(key=lambda x: x["ranking_score"])
    for i, row in enumerate(summary, start=1):
        row["rank"] = i
    return summary


def write_outputs(summary: List[Dict], runs: List[Dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "sweep_summary.json"
    csv_path = output_dir / "sweep_summary.csv"
    md_path = output_dir / "sweep_summary.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"summary": summary, "runs": runs}, f, indent=2)

    header = [
        "rank",
        "preset",
        "runs",
        "mean_eer",
        "std_eer",
        "mean_far",
        "mean_frr",
        "mean_ber",
        "mean_entropy",
        "mean_min_entropy",
        "mean_stability",
        "ranking_score",
    ]

    with csv_path.open("w", encoding="utf-8") as f:
        f.write(",".join(header) + "\n")
        for row in summary:
            vals = [str(row[h]) for h in header]
            f.write(",".join(vals) + "\n")

    lines = []
    lines.append("# Sweep Summary")
    lines.append("")
    lines.append("| Rank | Preset | EER | FAR | FRR | BER | Entropy | Min-Entropy | Stability | Score |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in summary:
        lines.append(
            f"| {row['rank']} | {row['preset']} | {row['mean_eer']:.4f} | {row['mean_far']:.4f} | {row['mean_frr']:.4f} | {row['mean_ber']:.4f} | {row['mean_entropy']:.4f} | {row['mean_min_entropy']:.4f} | {row['mean_stability']:.4f} | {row['ranking_score']:.4f} |"
        )

    lines.append("")
    lines.append("## Best Preset Parameters")
    lines.append("")
    best = summary[0]
    lines.append(f"Best: **{best['preset']}**")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(best["params"], indent=2))
    lines.append("```")

    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved summary JSON: {json_path}")
    print(f"Saved summary CSV: {csv_path}")
    print(f"Saved summary Markdown: {md_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paper-guided parameter sweep and aggregate best settings")
    parser.add_argument("--python-exe", type=str, default="python")
    parser.add_argument("--output-dir", type=str, default="outputs")

    parser.add_argument("--dataset", type=str, default="synthetic", choices=["synthetic", "folder"])
    parser.add_argument("--dataset-root", type=str, default="")
    parser.add_argument("--grayscale", action="store_true")

    parser.add_argument("--num-users", type=int, default=48)
    parser.add_argument("--samples-per-user", type=int, default=14)

    parser.add_argument("--backbone", type=str, default="custom_cnn", choices=["custom_cnn", "resnet18", "resnet50", "efficientnet_b0"])
    parser.add_argument("--pretrained-backbone", action="store_true")
    parser.add_argument("--embedding-dim", type=int, default=384)
    parser.add_argument("--key-bits", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--noise-std", type=float, default=0.08)
    parser.add_argument("--eval-ratio", type=float, default=0.2)

    parser.add_argument("--accept-threshold", type=float, default=0.18)
    parser.add_argument("--eval-impostor-pairs", type=int, default=2500)
    parser.add_argument("--target-entropy", type=float, default=0.9)
    parser.add_argument("--objective-entropy-weight", type=float, default=0.25)
    parser.add_argument("--early-patience", type=int, default=8)

    parser.add_argument("--seeds", type=str, default="13,23,33")
    parser.add_argument("--epoch-scale", type=float, default=1.0)
    parser.add_argument("--max-epochs", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]

    if args.dataset == "folder" and not args.dataset_root:
        raise ValueError("--dataset-root is required for folder dataset")

    presets = default_presets()
    all_runs = []

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for preset in presets:
        for seed in seeds:
            result = run_training(
                python_exe=args.python_exe,
                base_args=args,
                preset=preset,
                seed=seed,
                output_dir=out_dir,
            )
            all_runs.append(result)

    summary = summarize(all_runs, target_entropy=args.target_entropy)
    write_outputs(summary, all_runs, out_dir)

    print("\nTop preset:")
    print(summary[0]["preset"])
    print("Ranking score:", f"{summary[0]['ranking_score']:.4f}")


if __name__ == "__main__":
    main()

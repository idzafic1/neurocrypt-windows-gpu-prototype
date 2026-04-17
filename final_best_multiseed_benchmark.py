import argparse
import csv
import json
import statistics
import subprocess
from pathlib import Path
from typing import Dict, List


def load_best_params(sweep_summary_json: Path) -> Dict:
    with sweep_summary_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    summary = payload.get("summary", [])
    if not summary:
        raise ValueError(f"No summary entries found in {sweep_summary_json}")
    return summary[0]


def run_train_for_seed(
    python_exe: str,
    args: argparse.Namespace,
    best_entry: Dict,
    seed: int,
    output_dir: Path,
) -> Dict:
    params = best_entry["params"]
    run_name = f"final_best_{best_entry['preset']}_s{seed}"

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
        args.dataset,
        "--backbone",
        args.backbone,
        "--eval-ratio",
        str(args.eval_ratio),
        "--noise-std",
        str(args.noise_std),
        "--key-bits",
        str(args.key_bits),
        "--embedding-dim",
        str(args.embedding_dim),
        "--dropout",
        str(args.dropout),
        "--accept-threshold",
        str(args.accept_threshold),
        "--eval-impostor-pairs",
        str(args.eval_impostor_pairs),
        "--target-entropy",
        str(args.target_entropy),
        "--objective-entropy-weight",
        str(args.objective_entropy_weight),
        "--early-stopping",
        "--early-patience",
        str(args.early_patience),
        "--skip-default-checkpoint",
    ]

    if args.dataset == "folder":
        cmd.extend(["--dataset-root", args.dataset_root])
    else:
        cmd.extend(["--num-users", str(args.num_users), "--samples-per-user", str(args.samples_per_user)])

    if args.grayscale:
        cmd.append("--grayscale")
    if args.pretrained_backbone:
        cmd.append("--pretrained-backbone")

    for k, v in params.items():
        if k == "epochs" and args.epochs_override > 0:
            v = str(args.epochs_override)
        cmd.extend([f"--{k}", str(v)])

    print("=" * 100)
    print(f"Running final benchmark seed={seed}")
    print("Command:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    history_path = output_dir / f"{run_name}_history.json"
    with history_path.open("r", encoding="utf-8") as f:
        history = json.load(f)

    best_row = min(history, key=lambda x: x["objective"])
    return {
        "seed": seed,
        "run_name": run_name,
        "best_row": best_row,
    }


def aggregate(runs: List[Dict], best_entry: Dict) -> Dict:
    def collect(metric: str) -> List[float]:
        return [float(r["best_row"][metric]) for r in runs]

    metrics = {
        "eer": collect("eer"),
        "far": collect("far"),
        "frr": collect("frr"),
        "ber": collect("ber"),
        "bit_entropy": collect("bit_entropy"),
        "min_entropy": collect("min_entropy"),
        "key_stability": collect("key_stability"),
    }

    agg = {}
    for k, vals in metrics.items():
        agg[f"mean_{k}"] = statistics.mean(vals)
        agg[f"std_{k}"] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    return {
        "preset": best_entry["preset"],
        "params": best_entry["params"],
        "runs": runs,
        "aggregate": agg,
    }


def write_outputs(report: Dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "final_best_multiseed_summary.json"
    csv_path = output_dir / "final_best_multiseed_summary.csv"
    md_path = output_dir / "final_best_multiseed_summary.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    agg = report["aggregate"]
    rows = [
        ("EER", agg["mean_eer"], agg["std_eer"]),
        ("FAR", agg["mean_far"], agg["std_far"]),
        ("FRR", agg["mean_frr"], agg["std_frr"]),
        ("BER", agg["mean_ber"], agg["std_ber"]),
        ("Entropy", agg["mean_bit_entropy"], agg["std_bit_entropy"]),
        ("MinEntropy", agg["mean_min_entropy"], agg["std_min_entropy"]),
        ("Stability", agg["mean_key_stability"], agg["std_key_stability"]),
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "mean", "std"])
        writer.writerows(rows)

    lines = []
    lines.append("# Final Best Multi-Seed Benchmark")
    lines.append("")
    lines.append(f"Preset: {report['preset']}")
    lines.append("")
    lines.append("| Metric | Mean | Std |")
    lines.append("|---|---:|---:|")
    for m, mean_v, std_v in rows:
        lines.append(f"| {m} | {mean_v:.6f} | {std_v:.6f} |")

    lines.append("")
    lines.append("## Parameters")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(report["params"], indent=2))
    lines.append("```")

    with md_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {md_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run long multi-seed benchmark from best sweep preset")
    parser.add_argument("--python-exe", type=str, default="python")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--sweep-summary", type=str, default="outputs/sweep_summary.json")
    parser.add_argument("--seeds", type=str, default="13,23,33")
    parser.add_argument("--epochs-override", type=int, default=0)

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
    parser.add_argument("--early-patience", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset == "folder" and not args.dataset_root:
        raise ValueError("--dataset-root is required for folder dataset")

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_entry = load_best_params(Path(args.sweep_summary))

    runs = []
    for seed in seeds:
        runs.append(run_train_for_seed(args.python_exe, args, best_entry, seed, out_dir))

    report = aggregate(runs, best_entry)
    write_outputs(report, out_dir)


if __name__ == "__main__":
    main()

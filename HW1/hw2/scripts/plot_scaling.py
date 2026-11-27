import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


def read_runs(root):
    rows = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = yaml.safe_load((metrics_path.parent / "config.yaml").read_text(encoding="utf-8"))
        layers = config["model"]["n_layers"]
        width = config["model"]["dim"]
        tokens = metrics["tokens_seen"]
        params = metrics["params_non_embedding"]
        seq_len = config["train"]["seq_len"]
        flops = 6 * params * tokens + 12 * layers * width * seq_len * tokens
        rows.append({
            "name": metrics["name"],
            "dim": width,
            "n_layers": layers,
            "params_non_embedding": params,
            "tokens_seen": tokens,
            "estimated_train_flops": flops,
            "val_bpb": metrics["val_bpb"],
            "run_dir": str(metrics_path.parent),
        })
    if not rows:
        raise SystemExit(f"No completed scaling runs found under {root}")
    return rows


def plot(rows, x_key, x_label, output):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([row[x_key] for row in rows], [row["val_bpb"] for row in rows], "o-")
    for row in rows:
        ax.annotate(row["name"], (row[x_key], row["val_bpb"]), xytext=(5, 5), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel(x_label)
    ax.set_ylabel("Validation bits per byte (lower is better)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "sweeps" / "hw2_scaling",
    )
    args = parser.parse_args()
    rows = read_runs(args.root)
    csv_path = args.root / "scaling_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, "params_non_embedding", "Non-embedding parameters", args.root / "bpb_vs_parameters.png")
    plot(rows, "estimated_train_flops", "Estimated training FLOPs (6ND plus attention)", args.root / "bpb_vs_flops.png")
    print(f"Wrote {csv_path} and scaling plots")


if __name__ == "__main__":
    main()

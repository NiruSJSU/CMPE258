import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1] / "results" / "benchmarks"
CHANCE = {"arc_easy": 0.25, "arc_challenge": 0.25, "hellaswag": 0.25, "mmlu": 0.25, "gsm8k": 0.0}
METRIC_KEYS = ("acc_norm,none", "acc,none", "exact_match,flexible-extract", "exact_match,strict-match")


def read_results():
    rows = []
    latest_by_job = {}
    for candidate in ROOT.rglob("results_*.json"):
        previous = latest_by_job.get(candidate.parent)
        if previous is None or candidate.stat().st_mtime > previous.stat().st_mtime:
            latest_by_job[candidate.parent] = candidate
    for file in latest_by_job.values():
        try:
            result = json.loads(file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        model = file.relative_to(ROOT).parts[1] if file.relative_to(ROOT).parts[0] == "hw3_small_models" else "SFT_" + file.relative_to(ROOT).parts[1]
        for task, metrics in result.get("results", {}).items():
            if task.startswith("mmlu_"):
                continue
            metric_key = next((key for key in METRIC_KEYS if key in metrics), None)
            if metric_key is None:
                continue
            value = float(metrics[metric_key])
            sample_meta = result.get("n-samples", {}).get(task, {})
            n = (
                sample_meta.get("effective")
                or sample_meta.get("original")
                or metrics.get("sample_count", {}).get(metric_key)
                or metrics.get("sample_len")
                or 0
            )
            stderr_key = metric_key.replace(",", "_stderr,")
            stderr = metrics.get(stderr_key)
            if stderr is None and n:
                stderr = math.sqrt(value * (1 - value) / n)
            rows.append({
                "model": model,
                "task": task,
                "metric": metric_key.split(",")[0],
                "value": value,
                "stderr": stderr,
                "n": n,
                "chance": CHANCE.get(task),
                "source": str(file),
            })
    return rows


def main():
    rows = read_results()
    if not rows:
        raise SystemExit(f"No lm_eval results found below {ROOT}")
    out = ROOT / "hw3_small_models"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "benchmark_summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tasks = list(dict.fromkeys(row["task"] for row in rows))
    models = list(dict.fromkeys(row["model"] for row in rows))
    fig, axes = plt.subplots(1, len(tasks), figsize=(max(12, 4 * len(tasks)), 5), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        subset = [row for row in rows if row["task"] == task]
        ax.bar(
            [row["model"] for row in subset],
            [row["value"] for row in subset],
            yerr=[row["stderr"] or 0 for row in subset],
            capsize=3,
        )
        chance = CHANCE.get(task)
        if chance is not None:
            ax.axhline(chance, color="red", linestyle="--", label=f"chance={chance:.0%}")
            ax.legend()
        ax.set_title(task)
        ax.set_ylabel("Accuracy")
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "benchmark_scores.png", dpi=160)
    plt.close(fig)
    print(f"Wrote {out / 'benchmark_summary.csv'} and benchmark_scores.png")


if __name__ == "__main__":
    main()

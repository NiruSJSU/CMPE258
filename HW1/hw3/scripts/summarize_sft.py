import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1] / "results" / "sft"


def main():
    rows = []
    for file in sorted(ROOT.glob("r*_s*/metrics.json")):
        metrics = json.loads(file.read_text(encoding="utf-8"))
        rank = int(file.parent.name.split("_")[0][1:])
        rows.append({
            "rank": rank,
            "seed": metrics["seed"],
            "train_examples": metrics["n_train_examples"],
            "val_examples": metrics["n_val_examples"],
            "before_response_loss": metrics["before_val_response_nll"],
            "after_response_loss": metrics["after_val_response_nll"],
            "before_response_ppl": metrics["before_val_response_ppl"],
            "after_response_ppl": metrics["after_val_response_ppl"],
            "run_dir": str(file.parent),
        })
    if not rows:
        raise SystemExit(f"No SFT metrics found under {ROOT}")
    output = Path(__file__).resolve().parents[1] / "results" / "sft" / "sft_summary.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    ranks = sorted(set(row["rank"] for row in rows))
    means = []
    deviations = []
    for rank in ranks:
        values = [row["after_response_loss"] for row in rows if row["rank"] == rank]
        means.append(sum(values) / len(values))
        deviations.append((sum((x - means[-1]) ** 2 for x in values) / max(len(values) - 1, 1)) ** 0.5)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(ranks, means, yerr=deviations, marker="o", capsize=4)
    ax.set_xlabel("LoRA rank")
    ax.set_ylabel("Held-out answer loss (nats/token)")
    ax.set_xticks(ranks)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output.with_name("sft_rank_loss.png"), dpi=160)
    plt.close(fig)
    print(f"Wrote {output} and sft_rank_loss.png")


if __name__ == "__main__":
    main()

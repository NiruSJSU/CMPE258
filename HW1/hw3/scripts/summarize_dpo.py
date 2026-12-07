import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1] / "results" / "dpo"


def main():
    rows = []
    for file in sorted(ROOT.glob("beta*_s*/metrics.json")):
        metrics = json.loads(file.read_text(encoding="utf-8"))
        beta = float(file.parent.name.split("_")[0].replace("beta", ""))
        rows.append({
            "beta": beta,
            "seed": metrics["seed"],
            "train_examples": metrics["n_train_examples"],
            "val_examples": metrics["n_val_examples"],
            "before_reward_accuracy": metrics["before_val_reward_acc"],
            "after_reward_accuracy": metrics["after_val_reward_acc"],
            "before_reward_margin": metrics["before_val_reward_margin"],
            "after_reward_margin": metrics["after_val_reward_margin"],
            "policy_prefers_chosen_before": metrics["before_val_policy_prefers_chosen"],
            "policy_prefers_chosen_after": metrics["after_val_policy_prefers_chosen"],
            "run_dir": str(file.parent),
        })
    if not rows:
        raise SystemExit(f"No DPO metrics found under {ROOT}")
    output = ROOT / "dpo_summary.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    betas = sorted(set(row["beta"] for row in rows))
    acc, margin, acc_err, margin_err = [], [], [], []
    for beta in betas:
        group = [row for row in rows if row["beta"] == beta]
        av = [row["after_reward_accuracy"] for row in group]
        mv = [row["after_reward_margin"] for row in group]
        acc.append(sum(av) / len(av))
        margin.append(sum(mv) / len(mv))
        acc_err.append((sum((v - acc[-1]) ** 2 for v in av) / max(len(av) - 1, 1)) ** 0.5)
        margin_err.append((sum((v - margin[-1]) ** 2 for v in mv) / max(len(mv) - 1, 1)) ** 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].errorbar(betas, acc, yerr=acc_err, marker="o", capsize=4)
    axes[0].axhline(0.5, color="red", linestyle="--", label="chance=50%")
    axes[0].set_ylabel("Held-out reward accuracy")
    axes[0].legend()
    axes[1].errorbar(betas, margin, yerr=margin_err, marker="o", capsize=4)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Held-out implicit reward margin")
    for ax in axes:
        ax.set_xlabel("DPO beta")
        ax.set_xticks(betas)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "dpo_beta_metrics.png", dpi=160)
    plt.close(fig)
    print(f"Wrote {output} and dpo_beta_metrics.png")


if __name__ == "__main__":
    main()

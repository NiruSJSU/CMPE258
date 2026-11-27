import argparse
import csv
import json
import re
from pathlib import Path


def load_run(run_dir):
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    eval_path = run_dir / "eval_log.jsonl"
    evaluations = [
        json.loads(line)
        for line in eval_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ] if eval_path.exists() else []
    stdout_path = run_dir / "stdout.log"
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace") if stdout_path.exists() else ""
    data_match = re.search(r"\[data\].*?train ([\d,]+) tok", stdout)
    train_tokens = int(data_match.group(1).replace(",", "")) if data_match else None
    passes = metrics["tokens_seen"] / train_tokens if train_tokens else None
    best = min((row["bpb"] for row in evaluations if "bpb" in row), default=None)
    return {
        "name": metrics["name"],
        "tokenizer": metrics["tokenizer"],
        "seed": metrics["seed"],
        "steps": metrics["steps"],
        "tokens_seen": metrics["tokens_seen"],
        "train_tokens": train_tokens,
        "passes": passes,
        "best_eval_bpb": best,
        "final_val_bpb": metrics["val_bpb"],
        "run_dir": str(run_dir),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "sweeps" / "hw2_tokenizers",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    rows = [load_run(path.parent) for path in sorted(args.root.rglob("metrics.json"))]
    if not rows:
        raise SystemExit(f"No completed runs found under {args.root}")
    output = args.out or args.root / "tokenizer_summary.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output}")
    for row in rows:
        print(
            f"{row['name']:24} best={row['best_eval_bpb']} "
            f"final={row['final_val_bpb']:.4f} passes={row['passes']}"
        )


if __name__ == "__main__":
    main()

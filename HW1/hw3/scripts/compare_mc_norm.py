import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HW3_ROOT = Path(__file__).resolve().parents[1]
LLM_SOURCE = HW3_ROOT.parent / "DeepDataMiningLearning" / "DeepDataMiningLearning" / "llm"
sys.path.insert(0, str(LLM_SOURCE))

from nanolm.benchmarks import arc_items


def compare(model_name, limit, dtype, device):
    torch_dtype = torch.float32 if dtype == "fp32" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype).to(device)
    model.eval()
    rows = []
    for index, item in enumerate(arc_items()[:limit]):
        character_norms, token_norms = [], []
        character_lengths, token_lengths = [], []
        for choice in item["choices"]:
            full = tokenizer(item["context"] + choice, add_special_tokens=False)["input_ids"]
            n_context = len(tokenizer(item["context"], add_special_tokens=False)["input_ids"])
            ids = torch.tensor([full], device=device)
            with torch.inference_mode():
                log_probs = model(ids).logits.float().log_softmax(-1)[0, n_context - 1:-1]
            score = log_probs.gather(-1, ids[0, n_context:, None]).sum().item()
            n_choice_tokens = max(len(full) - n_context, 1)
            character_lengths.append(max(len(choice.lstrip(" ")), 1))
            token_lengths.append(n_choice_tokens)
            character_norms.append(score / character_lengths[-1])
            token_norms.append(score / n_choice_tokens)
        char_prediction = max(range(len(character_norms)), key=character_norms.__getitem__)
        token_prediction = max(range(len(token_norms)), key=token_norms.__getitem__)
        rows.append({
            "index": index,
            "label": item["label"],
            "character_prediction": char_prediction,
            "token_prediction": token_prediction,
            "flipped": char_prediction != token_prediction,
            "character_correct": char_prediction == item["label"],
            "token_correct": token_prediction == item["label"],
            "choice_char_lengths": json.dumps(character_lengths),
            "choice_token_lengths": json.dumps(token_lengths),
            "character_norm_scores": json.dumps(character_norms),
            "token_norm_scores": json.dumps(token_norms),
            "context": item["context"],
            "choices": " || ".join(choice.strip() for choice in item["choices"]),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare character and token normalization on ARC-Easy.")
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-360M")
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results" / "crosscheck" / "normalization_flips.csv")
    args = parser.parse_args()
    rows = compare(args.model, args.limit, args.dtype, args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    n = len(rows)
    flips = sum(row["flipped"] for row in rows)
    char_acc = sum(row["character_correct"] for row in rows) / n
    token_acc = sum(row["token_correct"] for row in rows) / n
    print(f"n={n} char_acc={char_acc:.4f} token_acc={token_acc:.4f} flips={flips}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

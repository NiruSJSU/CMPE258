# HW 3 — Working with modern LLMs

**GitHub repository (report, code, and findings):** [NiruSJSU/CMPE258](https://github.com/NiruSJSU/CMPE258)

## Setup

Windows; Python 3.11; PyTorch 2.5.1+cu121; Transformers 4.57.3; `lm_eval`
0.4.13; CUDA on an RTX 4070. Transformers was upgraded in the local GPU virtual
environment because nanolm passes `dtype=` to `from_pretrained`, which Transformers
4.46.3 rejected. `pip check` passes. The models were evaluated with bf16 for FineWeb
bpb and fp32 for benchmark scoring.

## 1. Small-model evaluation

| Model | Parameters | FineWeb bpb (200 docs) | ARC-Easy acc_norm | ARC-Challenge acc_norm | HellaSwag acc_norm | MMLU acc | GSM8K exact match |
|---|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2-135M | 135M | 1.0100 | 55.3% ± 2.9 | 27.7% ± 2.6 | 43.7% ± 2.9 | 24.3% ± 0.4 | 2.0% ± 1.4 |
| SmolLM2-360M | 360M | 0.9282 | 66.3% ± 2.7 | 36.3% ± 2.8 | 55.3% ± 2.9 | 26.3% ± 0.4 | 5.0% ± 2.2 |
| Qwen2.5-0.5B | 494M | 0.9511 | 57.0% ± 2.9 | 32.7% ± 2.7 | 49.7% ± 2.9 | 49.5% ± 0.5 | 34.0% ± 4.8 |

bpb uses the shared FineWeb validation documents (200 docs/model), 1,024-token
non-overlapping windows, and bf16 inference. Longer source documents are chunked
before model calls; the tokenizer's max-length warning reflects document tokenization,
not an overlength model input.

Cells show accuracy ± one standard error in percentage points; SE is
`sqrt(p*(1-p)/n)`. n=300 for ARC/HellaSwag, 10,908 for aggregate MMLU (300 per
subject where available), and 100 for GSM8K. Chance is 25% for the four-way
multiple-choice tasks and 0% for exact-match GSM8K. The generated error-bar figure
with chance lines is `results/benchmarks/hw3_small_models/benchmark_scores.png`.

SmolLM2-135M MMLU (24.3%) is at chance; ARC-Challenge (27.7% ± 2.6) is only
marginally above it. SmolLM2-360M MMLU (26.3%) is also near chance. On these
near-chance scores, small observed differences are weak evidence for ranking models;
the 300-item tasks alone have roughly 2.7–2.9 point standard errors. Qwen2.5-0.5B
is above chance on all five reported tasks, while the two SmolLM2 models have very
low GSM8K exact match.

### Model-card comparison

The model-card ARC average is not directly interchangeable with either ARC split;
MMLU-cloze and harness MMLU also differ in prompt/scoring protocol.

The [SmolLM2 model-card evaluation table](https://huggingface.co/HuggingFaceTB/SmolLM2-360M#evaluation)
publishes these zero-shot LightEval values (GSM8K is 5-shot): SmolLM2-135M has
HellaSwag 42.1, ARC average 43.9, MMLU-cloze 31.5, GSM8K 1.4; SmolLM2-360M has
54.5, 53.0, 35.8, and 3.2; Qwen2.5-0.5B has 51.2, 45.4, 33.7, and 33.4.
Our GSM8K setup is also 5-shot, but prompt formatting and generation/scoring details
can still differ. The cards describe HellaSwag as zero-shot and report log-likelihood
multiple-choice results; this run uses `lm_eval` zero-shot harness prompts and
normalized choice log-likelihood. ARC averages cannot be compared directly to either
ARC split here, and card MMLU-cloze is not the harness's MMLU task. These are
reference points, not exact apples-to-apples replications. The selected checkpoints
are base models, so no chat template or thinking mode was used; the cited evaluation
tables do not specify an inference precision.

On HellaSwag, all three measured scores are within one standard error of their
published values. GSM8K is also broadly consistent given only 100 generated examples
(Qwen2.5-0.5B: 34.0% ± 4.8 versus 33.4% published). The MMLU differences—especially
Qwen's 49.5% here versus 33.7% card MMLU-cloze—are not evidence of a direct
reproduction failure because the task variant and prompt/scorer differ. Our ARC
splits should not be averaged and compared as if identical to the card's ARC average.

## 2. Scoring-rule cross-check

For SmolLM2-360M, fp32, 300 ARC-Easy test items, zero-shot:

| Scorer | Accuracy | Normalized accuracy |
|---|---:|---:|
| nanolm character-normalized | 68.33% | 66.33% |
| lm_eval | 68.33% | 66.33% |
| token-normalized variant | 68.33% | 62.33% |

The nanolm scorer and `lm_eval` agree exactly. Their standard errors are 2.69 points
for accuracy and 2.73 points for normalized accuracy (`sqrt(p*(1-p)/300)`).
Changing the normalization denominator from choice characters to scored choice tokens
changes the normalized argmax on 76 / 300 answers (25.3%). Raw accuracy is unchanged;
normalized accuracy drops by 4.0 points. Among the flipped items, character
normalization was correct only in 35 and token normalization only in 23.

For example, on the Milky Way distance question, the choices `meter.`, `kilometer.`,
`light-year.`, and `astronomical unit.` have respectively 6/10/11/18 characters but
2/2/4/3 scored tokens. Character normalization predicts `astronomical unit.` while
token normalization predicts `light-year.` (the gold answer). The normalized scores
for those last two choices are -0.434 vs -0.695 per character, but -2.606 vs -1.912
per token. Token counts and character counts are not proportional: hyphens, spaces,
and subword segmentation change the denominator and thus the relative normalized
likelihood. Per-choice lengths, scores, and all flips are in
`results/crosscheck/normalization_flips.csv`.

## 3. SFT rank sweep and alignment tax

SmolLM2-360M, fixed 2,000 Alpaca train examples / 100 held-out examples, 250 steps,
matched seeds 1337 and 42:

The same fixed dataset selection was used for both seeds; prompts/responses were
formatted with the tokenizer's chat template where available, and loss was computed
only over assistant response tokens.

| LoRA rank | Held-out response loss before | Held-out response loss after |
|---:|---:|---:|
| 4 | 1.4871 | 1.3315 (seed 1337); 1.3343 (seed 42); mean 1.3329 ± 0.0020 |
| 16 | 1.4871 | 1.3309 (seed 1337); 1.3343 (seed 42); mean 1.3326 ± 0.0024 |
| 64 | 1.4871 | 1.3306 (seed 1337); 1.3335 (seed 42); mean 1.3320 ± 0.0021 |

All ranks reduced held-out response loss by about 0.154 nats/token (roughly 10.4%).
The between-rank difference in mean loss is only 0.0009 nats/token, much smaller
than the seed-to-seed spread; in this short run, increasing rank from 4 to 64 did
not produce a measurable held-out-loss improvement. The fixed validation examples
are only 100, so these small loss differences should not be overinterpreted.

Matched greedy-generation samples (same five prompts, 128-token cap) illustrate a
formatting change but not reliable factual improvement:

| Prompt | Before SFT | After SFT (rank 16, seed 1337) |
|---|---|---|
| “Explain what a language model is to a 10-year-old.” | “A language model is a mathematical model that can be used to predict the next word in a sequence…” | “A language model is a type of artificial intelligence that is used to predict the next word or phrase…” (then repeats the explanation) |
| “Write a haiku about autumn.” | A prose explanation about autumn, followed by lesson/activity instructions. | “Autumn's golden glow / Fades to a soft, warm glow / Nature's silent symphony.” |

SFT made the poem prompt more poem-like and reduced the response loss, but generations
still contain repetition, truncation, and factual mistakes (for example, another
sample says Paris is in Normandy). The 128-token cap can truncate otherwise continuing
answers.

Alignment-tax check (SmolLM2-360M base versus the rank-16/seed-1337 adapter, same
zero-shot prompts, 300 items except MMLU and GSM8K):

| Task | Base | After SFT | Paired score change |
|---|---:|---:|---:|
| ARC-Easy acc_norm | 66.3% ± 2.7 | 67.0% ± 2.7 | +0.7 pp |
| ARC-Challenge acc_norm | 36.3% ± 2.8 | 36.3% ± 2.8 | 0.0 pp |
| HellaSwag acc_norm | 55.3% ± 2.9 | 55.3% ± 2.9 | 0.0 pp |
| MMLU acc (n=10,908) | 26.3% ± 0.4 | 27.1% ± 0.4 | +0.9 pp |
| GSM8K flexible exact match (n=100, 5-shot) | 5.0% ± 2.2 | 8.0% ± 2.7 | +3.0 pp |

Error bars are binomial standard errors, `sqrt(p*(1-p)/n)`. ARC-Challenge and
HellaSwag are unchanged at the reported precision; the ARC-Easy and MMLU movements
are small relative to their uncertainties. GSM8K changes by three answers out of
100, but its uncertainty is also large. These measurements do not show a clear
benchmark alignment tax at this budget; the modest positive shifts are not evidence
of a reliable gain. The benchmark runner did not persist its aggregate JSON for the
adapter because lm_eval reported a `FileNotFoundError` while writing the output
path; the scores above are transcribed from the completed run's printed result
tables. The fine-tuning metrics, sample outputs, and rank-sweep summary were saved
normally.

## 4. DPO beta sweep

Qwen2.5-0.5B-Instruct, UltraFeedback, 800 train / 100 held-out preference pairs,
100 steps, matched seeds 1337 and 42:

| Beta | Held-out reward accuracy (mean ± SD) | Held-out margin (mean ± SD) |
|---:|---:|---:|
| 0.05 | 67.0% ± 1.4 pp | 0.494 ± 0.036 |
| 0.1 | 69.5% ± 2.1 pp | 0.682 ± 0.072 |
| 0.5 | 68.5% ± 4.9 pp | 1.453 ± 0.316 |

The before-DPO reward accuracy was 50% (ties count as half correct). The
`dpo_beta_metrics.png` figure plots the two-seed mean and standard deviation.
The reported margin is the DPO implicit reward margin,
`beta * [(log pi(chosen)-log ref(chosen)) - (log pi(rejected)-log ref(rejected))]`;
its magnitude is beta-scaled, so the larger value at beta 0.5 is not directly
evidence of a better policy. Reward accuracy is based on the sign of that margin.

The policy's own chosen-answer preference is a separate metric (mean ± seed SD):
61.0% ± 0.0 before DPO, then 66.0% ± 1.4 at beta 0.05, 64.5% ± 2.1 at beta
0.1, and 59.5% ± 0.7 at beta 0.5. Thus the implicit reward accuracy improves over
the 50% tie baseline for all betas, but the policy-preference metric does not improve
monotonically and is below its initial 61% at beta 0.5. At n=100, binomial SE for
accuracy near these values is about 4.5–4.9 percentage points, so the two-seed
ranking differences are inconclusive.

Greedy samples (same five prompts, 128-token cap) show small style/wording changes,
not a consistent factual improvement. On “Write a haiku about autumn,” the base
sample was “Leaves whisper to the ground, / Crisp air stirs in the breeze, /
Autumn's breath descends”; beta 0.1 produced “Leaves whisper to the ground, /
Crisp air carries the scent of fall, / Autumn's breath descends.” Both are
formatted as haiku. On the translation prompt, beta 0.5 seed 1337 returned the
correct Chinese characters `早上好` but attached the incorrect pinyin
`Wǎng bù duì`; the base model's romanization was also wrong. Longer explanations
remain verbose, and the health-tip answer is cut off at the fixed generation cap.
The examples therefore do not support claiming DPO fixed factuality or reliably
improved helpfulness. The six-run metrics, generated samples, and plot are in
`results/dpo/`.

## 5. Architecture and cache

Config-based parameter estimate, with the tied embedding counted once:

| Component | Qwen3.5-2B |
|---|---:|
| Text embedding | 508.56M |
| Text MLPs | 905.97M |
| Text linear attention (projections, convolution, recurrent parameters) | 379.11M |
| Text full attention | 88.08M |
| Text normalization parameters | 0.106M |
| **Text stack total** | **1,881.83M** |
| Vision patch/position embeddings | 3.93M |
| Vision blocks | 302.31M |
| Vision merger | 25.17M |
| **Estimated text + vision total** | **2,213.24M** |

The estimate follows the [Qwen3.5-2B config](https://huggingface.co/Qwen/Qwen3.5-2B/raw/main/config.json)
and [Transformers' Qwen3.5 implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py).
The comparable Qwen3-1.7B text stack is about 1,720.57M parameters from its
[config](https://huggingface.co/Qwen/Qwen3-1.7B/raw/main/config.json).
These totals count the inference text/vision backbone and tied LM embedding once;
the config's auxiliary MTP head is not included in the backbone estimate.

For batch 1, fp16/bf16 KV cache is 0.375 GiB at 32,768 tokens and 3.000 GiB at
262,144 tokens for Qwen3.5's six full-attention layers. The full-attention Qwen3-1.7B
estimate is 3.500 and 28.000 GiB, respectively; 262k is an extrapolation beyond its
40,960-token configured context. Qwen3.5's 18 linear-attention layers instead keep
fixed state: 4,718,592 recurrent elements (18 MiB at fp32) and 331,776 convolution
elements (0.63 MiB at fp16/bf16), independent of context length. Thus the hybrid
architecture cuts long-context attention-cache growth by about 9.3× here, while
retaining only a small fixed-state overhead.

## Questions

- Which benchmark scores are at or near chance? How useful are they for ranking small models?
- What changed and what did not change under SFT and DPO? Cite measured loss, task
  deltas, and sample excerpts. SFT lowered held-out answer loss by about 0.154
  nats/token but showed no clear alignment tax in these limited benchmarks. DPO
  raised implicit reward accuracy to 67.0–69.5% on average, while policy preference
  did not rise monotonically with beta and generations still contained factual errors.
- Why use hybrid attention? Quantify the memory growth at 32k and 262k relative to
  full attention and note any model context limits.

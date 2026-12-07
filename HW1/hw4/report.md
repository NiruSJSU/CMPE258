# HW4 / Final Project — Parameter Golf on a Laptop

**GitHub repository (report, code, and findings):** [NiruSJSU/CMPE258](https://github.com/NiruSJSU/CMPE258)

## Experimental protocol

Device: RTX 4070, CUDA, bf16; three matched seeds (1337, 42, 7). Baseline config:
[`configs/baseline.yaml`](./configs/baseline.yaml), inheriting
`L5_golf_mini.yaml`. Three matched seeds: 1337, 42, and 7. The training data is
the FineWeb golf training shard reused from HW2; the validation set is never used
for training. Each completed run used 2,500 steps (40,960,000 tokens) and final
evaluation used exactly 2,097,152 validation tokens.
Each run is limited to 41M tokens or 5,400 seconds, whichever comes first.
Final bpb is scored on the first 2,097,152 validation tokens.

## 1. Baseline reproduction

| Seed | Steps | Training tokens | Seconds | Validation bpb | Artifact MB |
|---:|---:|---:|---:|---:|---:|
| 1337 | 2,500 | 40,960,000 | 318 | 1.6324 | 6.113 |
| 42 | 2,500 | 40,960,000 | 314 | 1.6352 | 6.113 |
| 7 | 2,500 | 40,960,000 | 309 | 1.6370 | 6.113 |
| **Mean ± SD** | **2,500** | **40,960,000** | **314 ± 5** | **1.6349 ± 0.0023** | **6.113 ± 0.000** |

All runs reached the 2,500-step cap before the 5,400-second wall-clock cap. The
int8+LZMA artifact, including model-defining code, fit within the 6.5 MB budget.

![Validation bpb training curves across the 40.96M-token budget](submission/figures/training_curves.png)

*Figure 1. Periodic validation bpb estimates over training. Lower is better;
shaded bands show the variation across the three seeds.*

## 2. One-at-a-time ablations

| Technique | Seed 1337 bpb | Seed 42 bpb | Seed 7 bpb | Mean ± SD | Paired delta vs. baseline |
|---|---:|---:|---:|---:|---:|
| LeakyReLU² MLP | 1.6281 | 1.6301 | 1.6323 | 1.6302 ± 0.0021 | -0.0047 (paired p=0.0025) |
| Causal sliding window, 256 tokens | 1.6407 | 1.6422 | 1.6463 | 1.6431 ± 0.0029 | +0.0082 (paired p=0.0065) |

![Mean validation bpb by ablation configuration](submission/figures/validation_bpb_ablation.png)

*Figure 2. Mean validation bpb by configuration; error bars show ±1 standard
deviation across three seeds.*

The sliding-window change is causal: at position *t*, attention is restricted
to keys from `max(0, t-255)` through *t*. The unit tests check both future-token
independence and that tokens outside the window cannot affect a position. It is
an attention-pattern restriction, distinct from sliding-window validation scoring.
LeakyReLU² improved bpb by about 0.0047; the 256-token attention window worsened it
by about 0.0082. Treat the paired p-values cautiously: each comparison has only
three matched seeds.

## 3. Final stack and leave-one-out

| Configuration | Seed 1337 bpb | Seed 42 bpb | Seed 7 bpb | Mean ± SD | Paired delta vs. baseline |
|---|---:|---:|---:|---:|---:|
| LeakyReLU² + sliding-window-256 | 1.6349 | 1.6370 | 1.6396 | 1.6372 ± 0.0023 | +0.0023 (paired p=0.0128) |
| Stack minus LeakyReLU² (same as window-only ablation) | 1.6407 | 1.6422 | 1.6463 | 1.6431 ± 0.0029 | +0.0082 |
| Stack minus sliding window (same as LeakyReLU²-only ablation) | 1.6281 | 1.6301 | 1.6323 | 1.6302 ± 0.0021 | -0.0047 |

The leave-one-out rows exactly match the isolated ablations, so those trained
checkpoints are reused rather than rerun. The stack is worse than baseline by
0.0023 bpb even though LeakyReLU² alone helps: the sliding-window penalty is larger.
The combination is about 0.0012 bpb better than the sum of the two single-technique
effects would predict, a small sub-additive interaction relative to seed variation.
Accordingly, the selected final model is LeakyReLU² alone; adding the sliding
window does not improve the result.

## 4. Quantization and compressed artifact

The sweep below uses the selected LeakyReLU² model at seed 42 (unquantized
reference bpb 1.630084). Artifact budget counts compressed model bytes plus
22,787 bytes of model-defining source code. The same quantized bpb applies to
both compressors at each bit width.

| Quantization | Compressor | Compressed bytes | Artifact MB (incl. code) | Round-trip bpb | bpb cost vs. unquantized | ≤6.5 MB? |
|---|---|---:|---:|---:|---:|---|
| int8 | zlib | 6,092,624 | 6.115 | 1.630103 | +0.000019 | Yes |
| int8 | lzma | 6,099,156 | 6.122 | 1.630103 | +0.000019 | Yes |
| int6 | zlib | 4,627,312 | 4.650 | 1.631517 | +0.001432 | Yes |
| int6 | lzma | 4,475,448 | 4.498 | 1.631517 | +0.001432 | Yes |
| int5 | zlib | 4,081,632 | 4.104 | 1.636274 | +0.006190 | Yes |
| int5 | lzma | 3,758,364 | 3.781 | 1.636274 | +0.006190 | Yes |
| int4 | zlib | 3,250,264 | 3.273 | 1.657366 | +0.027281 | Yes |
| int4 | lzma | 3,026,296 | 3.049 | 1.657366 | +0.027281 | Yes |

## 5. Leaderboard row

| Final validation bpb (mean ± SD, 3 seeds) | Artifact size | Config |
|---|---:|---|
| **1.6302 ± 0.0021** | **6.122 MB** (int8 + LZMA, incl. code; representative seed 42) | `configs/experiments.yaml` (`leaky_relu2`) |

## What we learned that we did not expect

I expected the 256-token attention window to reduce computation and possibly act
as a useful regularizer. Instead it consistently raised validation bpb by about
0.0082 and did not meaningfully reduce training time (5.25 minutes on average
versus 5.23 minutes for the baseline at this short sequence length). LeakyReLU²
improved bpb by about 0.0047, but combining it with the window still finished
0.0023 bpb worse than baseline. The winning final model is therefore the
single-technique LeakyReLU² ablation rather than the combined stack. At this scale,
the clean single-technique ablation was more informative than a seemingly plausible
combined architecture.

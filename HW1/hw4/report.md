# HW4 / Final Project — Parameter Golf on a Laptop

**GitHub repository (report, code, and findings):** [NiruSJSU/CMPE258](https://github.com/NiruSJSU/CMPE258)

## Experimental protocol

Device: RTX 4070; precision and software versions: pending. Baseline config:
[`configs/baseline.yaml`](./configs/baseline.yaml), inheriting
`L5_golf_mini.yaml`. Three matched seeds: 1337, 42, and 7. The training data is
the FineWeb golf training shard; the validation set is never used for training.
Each run is limited to 41M tokens or 5,400 seconds, whichever comes first.
Final bpb is scored on the first 2,097,152 validation tokens.

## 1. Baseline reproduction

| Seed | Steps | Training tokens | Seconds | Validation bpb | Artifact MB |
|---:|---:|---:|---:|---:|---:|
| 1337 | — | — | — | — | — |
| 42 | — | — | — | — | — |
| 7 | — | — | — | — | — |
| **Mean ± SD** | | | | | |

Baseline expected to be near the L5 tutorial result; hardware and runtime can
change the number of tokens processed before the time cap.

## 2. One-at-a-time ablations

| Technique | Seed 1337 bpb | Seed 42 bpb | Seed 7 bpb | Mean ± SD | Paired delta vs. baseline |
|---|---:|---:|---:|---:|---:|
| LeakyReLU² MLP | — | — | — | — | — |
| Causal sliding window, 256 tokens | — | — | — | — | — |

The sliding-window change is causal: at position *t*, attention is restricted
to keys from `max(0, t-255)` through *t*. The unit tests check both future-token
independence and that tokens outside the window cannot affect a position.

## 3. Final stack and leave-one-out

| Configuration | Seed 1337 bpb | Seed 42 bpb | Seed 7 bpb | Mean ± SD | Paired delta vs. baseline |
|---|---:|---:|---:|---:|---:|
| LeakyReLU² + sliding-window-256 | — | — | — | — | — |
| Stack minus LeakyReLU² (same as window-only ablation) | — | — | — | — | — |
| Stack minus sliding window (same as LeakyReLU²-only ablation) | — | — | — | — | — |

Discuss whether the two individual effects add, interact, or depend on seed.

## 4. Quantization and compressed artifact

Report the final stack's quantization/compressor sweep. Artifact budget counts
the compressed model plus model-defining source code.

| Quantization | Compressor | Compressed bytes | Artifact MB (incl. code) | Round-trip bpb | bpb cost vs. unquantized | ≤6.5 MB? |
|---|---|---:|---:|---:|---:|---|
| int8 | zlib | — | — | — | — | — |
| int8 | lzma | — | — | — | — | — |
| int6 | zlib | — | — | — | — | — |
| int6 | lzma | — | — | — | — | — |
| int5 | zlib | — | — | — | — | — |
| int5 | lzma | — | — | — | — | — |
| int4 | zlib | — | — | — | — | — |
| int4 | lzma | — | — | — | — | — |

## 5. Leaderboard row

| Final validation bpb (mean ± SD, 3 seeds) | Artifact size | Config |
|---|---:|---|
| — | — MB | `configs/experiments.yaml` (`final_stack`) |

## What we learned that we did not expect

Pending measured results.

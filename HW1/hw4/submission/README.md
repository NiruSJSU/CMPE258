# HW4 results package

This folder contains compact, commit-ready results for the HW4 Parameter Golf
experiments. The full report is [`../report.md`](../report.md).

**Repository:** [NiruSJSU/CMPE258](https://github.com/NiruSJSU/CMPE258)

## Key findings

- The selected configuration is LeakyReLU²: **1.6302 ± 0.0021 bpb** over three
  matched seeds, compared with **1.6349 ± 0.0023** for baseline.
- The causal 256-token attention window worsened results to **1.6431 ± 0.0029**.
  Combining it with LeakyReLU² yielded **1.6372 ± 0.0023**, also worse than
  baseline.
- Each run used 40,960,000 training tokens and 2,097,152 validation tokens.
  Validation data was not used for training.
- The selected seed-42 checkpoint is **6.122 MB** with int8 + LZMA, including
  model-defining code, below the 6.5 MB limit.

## Included artifacts

- [`figures/validation_bpb_ablation.png`](figures/validation_bpb_ablation.png):
  mean validation bpb by configuration; error bars show ±1 standard deviation
  across three seeds.
- [`figures/training_curves.png`](figures/training_curves.png): validation bpb
  across the training token budget.
- [`ablation_summary.csv`](ablation_summary.csv): per-seed and aggregate
  ablation results.
- [`quantization.csv`](quantization.csv): selected checkpoint's bit-width and
  compressor results, including the code bytes in artifact size.

The figures are embedded in the full report. Keep this folder together with
`../report.md` when committing so the report's image links resolve.

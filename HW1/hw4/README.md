# HW4 / Final Project — Parameter Golf on a Laptop

This folder contains the baseline config, controlled ablation sweep, source change
for a causal sliding-window attention variant, tests, and report. Training and
validation use the existing FineWeb golf shards and the L5 41M-token / 90-minute
budget. Do not use validation data for training.

The measured techniques are:

- `leaky_relu2`: tutorial technique, isolated against the baseline.
- `sliding_window_size=256`: additional local-attention technique, isolated
  against the baseline. This key is implemented in
  `DeepDataMiningLearning\DeepDataMiningLearning\llm\nanolm\models\gpt.py`.
  This changes which keys the model can attend to; it is distinct from the
  tutorial's sliding-window *evaluation* option.
- `final_stack`: both techniques together.

The leave-one-out cases are the already-measured single-technique ablations:
`final_stack` minus LeakyReLU² is exactly `sliding_window_256`; minus the
sliding-window technique is exactly `leaky_relu2`. Reusing identical
configurations avoids spending compute on duplicate runs.

## Run

From `HW1\DeepDataMiningLearning\DeepDataMiningLearning\llm` in PowerShell:

```powershell
$python = (Resolve-Path ..\..\..\..\.venv-gpu\Scripts\python.exe).Path

# Validate all configs and the run plan without using the GPU.
& $python -m nanolm.sweep --sweep ..\..\..\hw4\configs\experiments.yaml --dry-run

# Three matched seeds for baseline, both one-at-a-time ablations, and final stack.
& $python -m nanolm.sweep --sweep ..\..\..\hw4\configs\experiments.yaml

# Paired results and training curves.
& $python -m nanolm.analyze ..\..\..\hw4\results\sweeps\hw4_parameter_golf_laptop `
  --baseline baseline --metric val_bpb

# Quantization/compressor sweep on each final-stack seed; use the raw 2M-token bpb
# as the reference and report the round-trip gap, bytes, and budget fit.
foreach ($seed in @(1337, 42, 7)) {
  & $python -m nanolm.compress `
    ..\..\..\hw4\results\sweeps\hw4_parameter_golf_laptop\final_stack_s$seed `
    --bits 8 6 5 4 --compressors zlib lzma --strides 0 `
    --eval-tokens 2097152
}

# Correctness suite, including causal and local-receptive-field checks.
& $python -m pytest nanolm\tests\test_nanolm.py -q
```

The sweep runner resumes by skipping runs with `metrics.json`. The configs retain
the L5 maximum of 2,500 steps and 5,400 seconds; the effective token budget is
the lower of those limits. Results are written to `HW1\hw4\results`, which is
ignored by Git until selected, compact summary artifacts are prepared.

Before using any benchmark number, confirm each run reports exactly 2,097,152
validation tokens, no more than 41,000,000 training tokens, and an artifact
including model plus model-defining code no larger than 6.5 MB. Record means and
standard deviations across matched seeds; treat leave-one-out effects as paired
differences, not as visual comparisons of single runs.

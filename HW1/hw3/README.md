# HW 3 experiments

This folder contains the HW3 experiment configurations, analysis scripts, results,
and report. The nanolm source is the neighboring
`DeepDataMiningLearning\DeepDataMiningLearning\llm` submodule; its files are not
modified by the assignment.

Use the repository's GPU environment from PowerShell:

```powershell
$python = (Resolve-Path ..\..\.venv-gpu\Scripts\python.exe).Path
Set-Location ..\DeepDataMiningLearning\DeepDataMiningLearning\llm
```

The nanolm model loader uses Transformers' `dtype=` argument; this setup was
validated with Transformers 4.57.3 (4.46.3 fails at model loading). UTF-8 mode and
output are enabled below to support Unicode model samples and `lm_eval`'s Windows
summary table.

The configured models are SmolLM2-135M, SmolLM2-360M, and Qwen2.5-0.5B. Each is
under 0.8B parameters. FineWeb shards are reused from `HW1\hw2\data\golf`.

## Run

```powershell
& $python -m nanolm.finetune -c ..\..\..\hw3\configs\eval_bpb.yaml model.name=HuggingFaceTB/SmolLM2-135M name=bpb_smollm2_135m
& $python -m nanolm.finetune -c ..\..\..\hw3\configs\eval_bpb.yaml model.name=HuggingFaceTB/SmolLM2-360M name=bpb_smollm2_360m
& $python -m nanolm.finetune -c ..\..\..\hw3\configs\eval_bpb.yaml model.name=Qwen/Qwen2.5-0.5B name=bpb_qwen25_05b

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
& $python -m nanolm.benchmarks run -c ..\..\..\hw3\configs\benchmarks.yaml --slots 1
& $python -m nanolm.benchmarks crosscheck HuggingFaceTB/SmolLM2-360M --limit 300
lm_eval --model hf --model_args pretrained=HuggingFaceTB/SmolLM2-360M,dtype=float32 --tasks arc_easy --num_fewshot 0 --limit 300 --batch_size 8 --device cuda --seed 1234 --output_path ..\..\..\hw3\results\crosscheck\lm_eval
& $python ..\..\..\hw3\scripts\compare_mc_norm.py

& $python -m nanolm.finetune -c ..\..\..\hw3\configs\sft.yaml model.lora_r=4 seed=1337 run_dir=..\..\..\hw3\results\sft\r4_s1337
```

Repeat the SFT command for ranks 4, 16, and 64 with seeds 1337 and 42, changing
`run_dir` for each run. Run DPO for beta 0.05, 0.1, and 0.5 with both seeds in the
same way, changing `train.dpo_beta` and `run_dir`.

After the base benchmark is complete, run
`configs/benchmarks_sft_r16.yaml` to compare the r=16, seed-1337 adapter with the
untuned SmolLM2-360M baseline. Then generate summaries and figures:

```powershell
& $python ..\..\..\hw3\scripts\summarize_benchmarks.py
& $python ..\..\..\hw3\scripts\summarize_sft.py
& $python ..\..\..\hw3\scripts\summarize_dpo.py
& $python ..\..\..\hw3\scripts/analyze_architecture.py
```

Generated checkpoints/adapters, raw model outputs, logs, and downloaded datasets are
ignored by Git. Summary tables, plots, and the report are the shareable results.

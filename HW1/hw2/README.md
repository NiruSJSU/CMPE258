# HW 2 experiments

These runs use the `nanolm` implementation in the neighboring
`DeepDataMiningLearning` clone. Configurations and generated outputs are kept here;
the source repository is not modified.

## Environment

Use Python 3.13 and install a CUDA-enabled PyTorch wheel, followed by the other
dependencies used by the repository. The default PyPI PyTorch wheel was CPU-only on
this Windows machine.

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
python -m pip install pyyaml sentencepiece tiktoken pandas matplotlib scipy huggingface_hub datasets
```

The commands below assume the current directory is
`HW1\DeepDataMiningLearning\DeepDataMiningLearning\llm`.

## Prepare FineWeb

```powershell
python -m nanolm.prepare --golf-shards 1 --dest ..\..\..\hw2\data\golf
```

This downloads the assignment's FineWeb train/validation shards and tokenizer.

## Run studies

```powershell
python -m nanolm.sweep --sweep ..\..\..\hw2\sweeps\tokenizers.yaml
python -m nanolm.sweep --sweep ..\..\..\hw2\sweeps\recipe.yaml
python -m nanolm.sweep --sweep ..\..\..\hw2\sweeps\scaling.yaml
python -m nanolm.sweep --sweep ..\..\..\hw2\sweeps\swiglu_extra.yaml
```

The sweep runner resumes completed runs. To analyze the tokenizer study:

```powershell
python ..\..\..\hw2\scripts\summarize_tokenizers.py
```

Analyze the recipe and scaling runs:

```powershell
python -m nanolm.analyze ..\..\..\hw2\results\sweeps\recipe --baseline textbook
python ..\..\..\hw2\scripts\plot_scaling.py
```

The optional SwiGLU experiment is analyzed with:

```powershell
python -m nanolm.analyze ..\..\..\hw2\results\sweeps\hw2_swiglu_extra --baseline gelu_constant_1k
```

Run outputs, logs, metrics, and figures are written under `hw2\results`. The FineWeb
download is under `hw2\data`.

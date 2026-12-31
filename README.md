# ASTER

## Installation

We recommend Linux, Python 3.12, and an NVIDIA GPU with BF16 support. Run all commands from the project root, which contains `ASTER-BERT`, `ASTER-DeiT`, `ASTER-ViT`, and `ASTER-LLAMA`.

```bash
conda create -n aster python=3.12 -y
conda activate aster
```

Install a PyTorch build compatible with your GPU and driver. The reference environment uses PyTorch 2.14.1+cu126. To match the remaining dependencies, install the following versions.

```bash
python -m pip install "transformers==5.27.1" "huggingface-hub==2.8.0" \
  "safetensors==0.8.0" "tokenizers==0.23.3" "numpy==2.5.5" \
  "pyarrow==26.0.1" "pillow==13.0.0" "scikit-learn==1.10.0"
```

Prepare only the models and datasets you plan to use. Before downloading them, make sure your Hugging Face account has access to the required repositories.

| Project | Hugging Face backbone checkpoint | Dataset | Full depth |
|---|---|---|---:|
| [ASTER-BERT](ASTER-BERT/) | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` | GLUE SST-2 | 6 |
| [ASTER-DeiT](ASTER-DeiT/) | `timm/deit_base_patch16_224.fb_in1k` | ImageNet-1K | 12 |
| [ASTER-ViT](ASTER-ViT/) | `timm/vit_base_patch16_224.orig_in21k_ft_in1k` | ImageNet-1K | 12 |
| [ASTER-LLAMA](ASTER-LLAMA/) | `meta-llama/Llama-3.1-8B` | BoolQ | 32 |

Each project's `setup.sh` stores backbone weights and data in its own `inputs/` directory and reuses existing files.

```bash
bash ASTER-BERT/setup.sh
bash ASTER-DeiT/setup.sh
bash ASTER-ViT/setup.sh
```

DeiT and ViT can share a single copy of `imagenet/validation.arrow`. To share it, pass the same `--assets PATH` to each project's `setup.sh` and to all DeiT and ViT commands below.

For Llama, choose one of the two setup options below. Keep using the same shell so that `MODEL_DIR` remains available to subsequent commands.

If you already have the Llama 3.1-8B base model in Hugging Face format, set `MODEL_DIR` to the directory containing the configuration, tokenizer, and all model weights.

```bash
export MODEL_DIR=/path/to/Meta-Llama-3.1-8B-hf
bash ASTER-LLAMA/setup.sh --model-dir "$MODEL_DIR"
```

Alternatively, download the model and the BoolQ dataset directly.

```bash
bash ASTER-LLAMA/setup.sh
export MODEL_DIR=ASTER-LLAMA/inputs/weights/llama
```

Before training, you can run the DistilBERT checks on CPU to verify routing constraints, agreement with the original model at full depth, and gradient flow. A successful run prints `"checks": "passed"`.

```bash
python ASTER-BERT/run.py check --device cpu
```

## Training layer-skipping policies

All four projects use `run.py train`. Set `--out` to a directory that does not yet exist. Checkpoints contain only the policy and its configuration, so evaluation also requires the corresponding backbone weights. To see the training options for a project, use `--help`, for example `python ASTER-LLAMA/run.py train --help`.

| Model | Depth options | Default batch size | Default training schedule | Checkpoint |
|---|---|---:|---|---|
| DistilBERT | `--min-layers` and `--bound` | 16 | 3 epochs, one update every 4 batches | Final epoch, saved as `best.pt` |
| DeiT | `--target-layers 4`, `6`, or `7` | 128 | 10 epochs | Best policy within budget, saved as `best.pt` |
| ViT | `--target-layers 4`, `6`, or `8` | 128 | 10 epochs | Best policy within budget, saved as `best.pt` |
| Llama 3.1-8B | `--min-layers` accepts values from 2 to 31 and defaults to 28, 24, and 16 | 4 | 256 steps per depth | One `aster-<depth>.pt` per depth |

Train a DistilBERT policy that executes at least 4 layers and DeiT and ViT policies that target 6 layers each.

```bash
python ASTER-BERT/run.py train --min-layers 4 --bound feasible --out runs/bert-4
python ASTER-DeiT/run.py train --target-layers 6 --out runs/deit-6
python ASTER-ViT/run.py train --target-layers 6 --out runs/vit-6
```

DistilBERT defaults to `--bound paper`. Under its strict upper bound on candidate layers, `--min-layers 3` requires at least 4 layers. The example above uses `--bound feasible` to set the minimum directly to 4. Both settings allow longer paths. DistilBERT saves the final policy without using the validation set for checkpoint selection.

DeiT and ViT evaluate the policy on the development set after each epoch. Every image must use at least the target number of layers, and the average across the development set must stay at or below that target. With a target of 6 layers, a single image that uses 7 layers disqualifies the epoch. The training script saves the policy with the highest development accuracy among qualifying epochs and raises an error if none qualify.

The following command trains Llama policies for three depths in sequence. Each policy starts from a separate initialization and trains for 256 steps.

```bash
python ASTER-LLAMA/run.py train --model-dir "$MODEL_DIR" \
  --preset base --min-layers 28 24 16 --steps 256 --out runs/llama-base
```

To train on the full dataset, replace `--steps` with `--epochs`. This example trains each policy for 3 epochs and evaluates it on the BoolQ validation set after each epoch.

```bash
python ASTER-LLAMA/run.py train --model-dir "$MODEL_DIR" \
  --preset multisample --min-layers 28 24 16 --epochs 3 --validate \
  --out runs/llama-multi
```

Single-epoch runs save checkpoints directly in the output directory. Multi-epoch runs save them in subdirectories such as `epoch-1/` and `epoch-2/`. For example, the third epoch produces `runs/llama-multi/epoch-3/aster-16.pt` for the 16-layer minimum. The `--validate` flag adds validation reports without changing how checkpoints are saved.

## Evaluation protocol

Use `full` to evaluate the full model and `eval` to evaluate a trained ASTER policy. For a fair comparison, use the same data split, examples, and batching scheme for both runs.

| Task | Evaluation data | Prediction method |
|---|---|---|
| SST-2 | All 872 validation examples | Pad or truncate inputs to 128 tokens and select the class with the highest score. |
| ImageNet-1K | 5,000 held-out images | Resize, center-crop to 224 × 224, and normalize images according to the backbone configuration. Report top-1 accuracy. |
| BoolQ | All 3,270 validation examples | Compare the scores of the `" no"` and `" yes"` tokens at the final prompt position. |

The vision projects sort the official ImageNet-1K validation set by image ID and use a class-stratified split with seed 42 to allocate 40,000 images to training, 5,000 to development, and 5,000 to testing. Removing 9 duplicates leaves 4,991 development images. Both `full` and `eval` default to the held-out `test` split. Use `--split dev` to evaluate on the development set.

For BoolQ, the model receives a BOS token followed by `{passage}\nQuestion: {question}?\nAnswer:`. It predicts yes only when `" yes"` (token ID 10035) scores higher than `" no"` (token ID 912). ASTER replaces the embedding of the final colon with a trainable vector. The full model keeps the original embedding. By default, Llama groups prompts of similar lengths into batches of variable size. The commands below use `--batch-size 4` for both evaluations.

### Full models

```bash
python ASTER-BERT/run.py full
python ASTER-DeiT/run.py full --split test
python ASTER-ViT/run.py full --split test
python ASTER-LLAMA/run.py full --model-dir "$MODEL_DIR" --batch-size 4
```

### ASTER models

```bash
python ASTER-BERT/run.py eval --checkpoint runs/bert-4/best.pt
python ASTER-DeiT/run.py eval --checkpoint runs/deit-6/best.pt --split test
python ASTER-ViT/run.py eval --checkpoint runs/vit-6/best.pt --split test

python ASTER-LLAMA/run.py eval --model-dir "$MODEL_DIR" --batch-size 4 \
  --checkpoint runs/llama-base/aster-28.pt \
               runs/llama-base/aster-24.pt \
               runs/llama-base/aster-16.pt
```

If you have the bundled vision policies, you can skip training and evaluate them by target depth.

```bash
python ASTER-DeiT/run.py eval --target-layers 6
python ASTER-ViT/run.py eval --target-layers 6
```

These commands load `inputs/weights/deit/aster-6.pt` and `inputs/weights/vit/aster-6.pt` from their respective project directories. The `--assets` option does not change where the scripts look for bundled policies, and `setup.sh` does not download them. Use `--checkpoint` to load a policy from another location.

The scripts print one JSON object per line. `accuracy_pct` reports accuracy as a percentage, and `avg_executed` reports the mean number of layers executed per example. `theoretical_speedup` is the full model depth divided by the mean executed depth. For example, a 12-layer model that executes 6 layers on average has a ratio of 2.0. Actual latency also depends on routing overhead, adapter computation, and how examples are grouped within a batch. The vision projects also report `in_budget` to indicate whether the policy meets the layer budget on the current split.

For a quick check, add `--limit 32` to `full` and `eval`. DistilBERT and the vision models use the first 32 examples from the selected split. Llama samples 32 validation questions using seed 43. Omit this option for a full evaluation.

## Note

This branch contains the latest implementation of ASTER. The original implementation is available in the [history branch](https://github.com/wjjkhl/ASTER/tree/history) for historical reference.

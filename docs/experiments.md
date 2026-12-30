# Training and evaluation

[GRIP-VLA](../README.md) / Experiments

All commands run from the repository root. Use Linux, Python 3.10–3.12, a CUDA GPU with BF16 support and an EGL driver for offscreen rendering. The training experiments used PyTorch 2.6 with torchvision 0.21. The separate component runs used PyTorch 2.8 with torchvision 0.23.

## 1. Prepare the environment

Activate a fresh Python environment and install a matching PyTorch and torchvision build for the GPU. The following commands install the remaining dependencies, fetch the pinned MoDE and LIBERO sources, and set up the simulator.

```bash
python -m pip install -r requirements.txt
python -m scripts.prepare
source env.sh
python -m scripts.prepare --check-only
```

Source `env.sh` in each new shell. The setup script verifies all 500 reset states and saves their float64 values as tensors in `cfg/init_files/`. Select one GPU with `CUDA_VISIBLE_DEVICES` before running the training and evaluation commands.

## 2. Build the training inputs

```bash
python -m scripts.prepare --data
python -m scripts.cache --verify-sha256
python -m phase.memory
python -m scripts.build_bank
```

The download includes the [MoDE checkpoint](https://huggingface.co/mbreuss/MoDE_LIBERO_10) and [ten demonstration files](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/main/libero_10), about 17 GB in total. To reuse an existing download, place the model in `data/model_cleaned.safetensors` and the HDF5 files in `data/libero_10/`. Run `python -m scripts.prepare --data --check-only` to verify them offline.

| Artifact | Contents |
|:--|:--|
| `data/features/00.pt` … `09.pt` | Paired visual features, command embeddings and ten-step action targets |
| `data/phase_train.pt` | Appearance and motion statistics between gripper transitions |
| `data/consensus.pt` | First-frame camera descriptors and the goal compatibility graph |

For each task the first 45 demonstrations supply training examples and the last five supply monitoring windows. Ten consecutive actions form one target. With unit stride, the training split has 120,379 windows.

## 3. Train a matched pair

```bash
python -m scripts.train base 243
python -m scripts.train phase 243
python -m scripts.fit_readout --seed 243 --device cuda
```

Both training commands initialize the action network from the same public weights. They use 2,000 AdamW updates, 192 windows per update and a learning rate of 0.00001. The image and language encoders stay frozen. The phase model adds memory readers after blocks 3, 6, 9 and 12.

The last command fits the spectral and gripper-conditioned weights using five windows from each training demonstration. They are saved under `runs/wave_read/` and `runs/grasp_basis/`. Replace 243 with 242 or 244 throughout to run the other checkpoint pairs.

## 4. Test instruction consistency

```bash
python -m scripts.evaluate --policy grip --seed 243 --limit 2
python -m scripts.evaluate --policy grip --seed 243
python -m scripts.evaluate --policy base --seed 243
python -m scripts.score runs/evaluation/heldout/{grip,base}/243/full
```

The first two requests use the same reset and different wordings. A full run resumes from completed JSON records. Use a fresh `--output` directory when changing a checkpoint or simulator configuration.

Each task cycles through three [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec) paraphrases over reset indices 32–49. At 18 shared basket starts, two extra commands change the requested objects. Each episode begins with five settling steps and allows up to 600 control steps. Scoring pairs requests by key, simulator state, initial images and noise seed.

## 5. Measure component effects

The development protocol uses the language subset of [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182) and reset indices 12–31. Fetch just the task map and LIBERO-10 definitions.

```bash
git clone --filter=blob:none --no-checkout https://github.com/sylvestf/LIBERO-plus.git deps/LIBERO-plus
git -C deps/LIBERO-plus sparse-checkout set libero/libero/benchmark libero/libero/bddl_files/libero_10
git -C deps/LIBERO-plus checkout --detach 4976dc30028e805ff8094b55501d532c48fec182
python -m language.manifest
python -m scripts.evaluate --split development --plan
```

The 603 requests comprise 200 original commands, 383 paraphrases and 20 goal switches.

```bash
for control in full no_memory raw_both raw_camera raw_value no_projection
do
  python -m scripts.evaluate --split development --policy grip --control "$control" --seed 243
done
python -m scripts.score --split development runs/evaluation/development/grip/243/{full,no_memory}
```

| Control | Intervention |
|:--|:--|
| `full` | Run the complete GRIP-VLA policy |
| `no_memory` | Bypass all four memory reads and zero the memory inputs to both residual heads |
| `raw_camera` | Condition the image encoders on the supplied instruction in single-goal scenes |
| `raw_value` | Retain the supplied language value in attention |
| `raw_both` | Apply both single-goal controls together |
| `no_projection` | Keep the original visual features in scenes with multiple supported goals |

The commands above evaluate all requests for each control. The visual and language contrasts use the 308 requests with a single supported reference and differing embeddings. The projection contrast uses 66 multi-goal paraphrases. The [analysis guide](../analysis/README.md) describes the matched subsets, external comparison records and replay summaries used for the six tables.

## Tests

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s analysis -v
```

The CPU tests cover reference selection, visual projection, the five-step action decoder, intervention controls, task pairing and table calculations.

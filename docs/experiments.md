# Training and evaluation

[GRIP-VLA](../README.md) / Experiments

All commands run from the repository root. Use Linux, Python 3.10–3.12, a CUDA GPU with BF16 support and an EGL driver for offscreen rendering. The training experiments used PyTorch 2.6 with torchvision 0.21. The separate component runs used PyTorch 2.8 with torchvision 0.23.

## Prepare the environment

Activate a fresh Python environment and install a matching PyTorch and torchvision build for the GPU. The following commands install the remaining dependencies, fetch the pinned MoDE and LIBERO sources, and set up the simulator.

```bash
python -m pip install -r requirements.txt
python -m scripts.prepare
source env.sh
python -m scripts.prepare --check-only
```

Source `env.sh` in each new shell. The setup script verifies all 500 reset states and saves their float64 values as tensors in `cfg/init_files/`. Select one GPU with `CUDA_VISIBLE_DEVICES` before running the training and evaluation commands.

## Local checkpoint

The two CSAR heads are in [weights](../weights/). The GRIP-VLA action checkpoint stays on the local machine. The public MoDE file supplies the frozen camera and language encoders.

With a local copy of the reference action checkpoint, set the path once. The verifier checks the SHA-256 digest before reading the state dictionary. The optional CPU pass loads the full network, pairs the first basket centroid with its instruction and evaluates all five DDIM steps.

```bash
MODEL=checkpoints/grip-vla.pt
python -m scripts.verify_checkpoint "$MODEL" --forward
```

The action network contains the demonstration centroids, motion descriptors, instruction embeddings and log counts. The loader uses those buffers for both memory retrieval and projection. The two-view gate also needs the training camera descriptors in `data/consensus.pt`.

* If you already have that camera bank, run `python -m scripts.prepare --model-only`.
* To build the bank from demonstrations, run `python -m scripts.prepare --data` and then `python -m scripts.build_bank --checkpoint "$MODEL"`. Only the initial training images and the stored instruction embeddings are needed for this step.

Run a short check and then resume the held-out evaluation.

```bash
python -m scripts.evaluate --checkpoint "$MODEL" --limit 2
python -m scripts.evaluate --checkpoint "$MODEL"
```

Outputs are kept in `runs/evaluation/heldout/grip/reference/full/`. For a table-level check without the local model, run `python analysis/recompute.py` with NumPy.

## Training

### Build the training inputs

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

### Train a matched pair

```bash
python -m scripts.train base
python -m scripts.train phase
python -m scripts.fit_readout --device cuda
```

Both policies start from the public MoDE action network. The image and language encoders stay frozen through 2,000 AdamW updates with batches of 192 and a learning rate of 0.00001. The phase backbone reads memory after blocks 3, 6, 9 and 12. The last command fits a new pair of readout heads to five windows from each of the 450 training demonstrations. These coefficients are stored under `runs/wave_read/` and `runs/grasp_basis/`.

### Evaluate the locally trained policies

```bash
python -m scripts.evaluate --policy grip
python -m scripts.evaluate --policy base
python -m scripts.score runs/evaluation/heldout/{grip,base}/0/full
```

Without `--checkpoint`, evaluation loads the locally trained run and its own readout weights. The default training directory is `runs/phase/0/`. To repeat training with a different initialization, supply the same integer to both training commands as a positional argument and pass it to fitting and evaluation via `--seed`. Use a fresh output directory for a different checkpoint or simulator configuration.

Each task cycles through three [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/eafdb809426b13153aa1e4c42d6601844217dfec) paraphrases over reset indices 32–49. At 18 shared basket starts, two extra commands change the requested objects. Each episode begins with five settling steps and allows up to 600 control steps. Scoring pairs requests by key, simulator state, initial images and noise seed.

## Component controls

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
for control in full no_memory raw_both raw_camera raw_value no_projection last dct; do
  python -m scripts.evaluate --split development --checkpoint "$MODEL" --control "$control"
done
python -m scripts.score --split development runs/evaluation/development/grip/reference/{full,no_memory}
```

Omit `--checkpoint "$MODEL"` for a locally trained pair and replace `reference` in the scoring path with its run directory.

| Control | Intervention |
|:--|:--|
| `full` | Grounded instructions, phase memory and CSAR |
| `no_memory` | Turn off all four reads and zero their inputs to both residual heads |
| `raw_camera` | Keep the supplied visual features on unique matches |
| `raw_value` | Keep the supplied language value on unique matches |
| `raw_both` | Keep both supplied inputs on unique matches |
| `no_projection` | Retain the original features in multi-goal scenes |
| `last` | Use the final DDIM estimate on matching shared-scene requests |
| `dct` | Fuse the five estimates without mean correction on those requests |

The visual and language comparison uses 308 single-goal paraphrases with distinct instruction embeddings. Projection uses 66 shared-scene paraphrases. The readout comparison uses the 60 requests with `route.segmented` set to true. The [analysis guide](../analysis/README.md) gives the evaluation subsets and the paired calculations for all seven tables.

## Tests

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s analysis -v
```

The tests cover grounding, memory interventions, readout coefficients, replay predictions, shared starts, scoring and the seven table calculations.

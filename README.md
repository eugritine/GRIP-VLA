<p align="center">
  <img src="docs/figures/grip-vla.svg" width="100%" alt="GRIP-VLA — Grounded Reference Instructions and Phase Memory for Vision-Language-Action Policies">
</p>

<p align="center">
  <strong>Yuan Luo</strong> · Yichun Li · Tianyu Zhu · Zizheng Li · Lyuwen Huang<sup>*</sup> · Kang Li<sup>**</sup>
  <br>
  Northwest A&amp;F University &nbsp; · &nbsp; Johns Hopkins University &nbsp; · &nbsp; University of Leeds
  <br>
  <sup>*</sup> Lyuwen Huang &nbsp; · &nbsp; <sup>**</sup> Kang Li &nbsp; · &nbsp; Corresponding authors
</p>

<p align="center">
  <a href="#results"><strong>Results</strong></a> &nbsp; / &nbsp;
  <a href="#architecture"><strong>Architecture</strong></a> &nbsp; / &nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp; / &nbsp;
  <a href="#videos"><strong>Videos</strong></a> &nbsp; / &nbsp;
  <a href="docs/experiments.md"><strong>Training &amp; evaluation</strong></a> &nbsp; / &nbsp;
  <a href="analysis/README.md"><strong>Reproduce the tables</strong></a>
</p>

**GRIP-VLA** uses demonstrations to identify the current phase of a manipulation task. The same phase memory guides how a reference instruction changes the visual features and which motion the robot retrieves for each action.

![Two executions of a basket task with visual projection disabled and enabled](docs/figures/rollout.webp)

> “Place both the letter soup and the tomato condiment inside the basket.”

Both executions start from the same views and retrieve the same instruction. With visual projection enabled, the robot places the soup in the basket at step **143** and adds the sauce at step **269**.

## Results

### Instruction consistency on LIBERO-10

Each of 180 held-out starts is evaluated twice, once per wording. At 18 shared basket starts, two further requests change the target pair. **All four** requires both wordings of both goals to succeed.

| Policy | Paraphrase | Original | Both wordings | All four |
|:--|--:|--:|--:|--:|
| [FLOWER](https://huggingface.co/mbreuss/flower_libero_10) | 158/180 · 87.78% | 168/180 · 93.33% | 150/180 · 83.33% | 13/18 |
| [Continued MoDE](https://github.com/intuitive-robots/MoDE_Diffusion_Policy) | 158/180 · 87.78% | **171/180 · 95.00%** | 152/180 · 84.44% | 14/18 |
| **GRIP-VLA** | **173/180 · 96.11%** | 168/180 · 93.33% | **162/180 · 90.00%** | **15/18** |

GRIP-VLA solves 21 paraphrases missed by continued MoDE and misses six that MoDE solves. The resulting gain is **8.33 percentage points** (paired 95% interval +3.33 to +13.33). Both wordings succeed at ten additional starts, a gain of **5.56 points** (0.00 to +10.56).

<details>
<summary><strong>Development comparisons and component effects</strong></summary>

On the 603 development requests, GRIP-VLA completes **579** (96.02%), including **369 of 383** paraphrases. Paraphrases account for 70 of its 71 additional successes over continued MoDE.

![Paired effects of the backbone, visual and language conditioning, projection and readout](docs/figures/ablation.webp)

| Comparison | Reference | GRIP-VLA | Change |
|:--|--:|--:|--:|
| Shared-scene paraphrases · visual projection | 50/66 | 66/66 | +24.24 pp |
| Fixed policy · phase memory reads | 562/603 | 579/603 | +2.82 pp |
| Matching instructions · final estimate vs. spectral readout | 55/60 | 58/60 | +5.00 pp |

The [analysis guide](analysis/README.md) links each comparison to the paired outcomes, sampling units and confidence intervals.

</details>

## Architecture

![Reference grounding, phase memory inside the action backbone and conditional spectral action readout](docs/figures/architecture.webp)

### 1 · Grounded reference instructions

Two camera views establish which goals the initial scene supports. The [resolver](grip_vla/retrieval.py) combines their intersection with sentence and token matches. When several goals remain plausible, a [projection](grip_vla/projection.py) preserves the differences in squared distance to the demonstrated phases. For each basket goal, eight directions suffice to preserve all 36 pairwise contrasts.

### 2 · Phase memory for action generation

[Readers after blocks 3, 6, 9 and 12](phase/model.py) let each action token retrieve motion from the demonstrations. Separate residual heads refine the arm and gripper commands.

![The two closed-gripper phases receive different attention weights as the robot changes objects](docs/figures/phase-memory.webp)

In five reserved demonstrations, slot 2 leads slot 4 by 4.7 points during the first grasp. Slot 4 leads by 5.6 points during the last grasp. This **10.3-point shift** distinguishes carrying the soup from carrying the sauce even when the gripper is closed in both cases.

<details>
<summary><strong>Reader placement and task-level effects</strong></summary>

Adjacent readers redistribute 5.26% of the attention mass on average, compared with 2.35% between adjacent denoising steps at a fixed reader.

![Attention over readers and denoising steps](docs/figures/phase-attention.webp)

Enabling the readers increases success from 54 to 63 of 66 requests on the mug and pudding task. Eight of the nine additional successes come from paraphrases.

![Per-task phase attention and paired effects of memory](docs/figures/task-effects.webp)

</details>

### 3 · Conditional spectral action readout

When a shared scene supports the selected goal and the instruction embeddings match exactly, [CSAR](grip_vla/readout.py) combines five denoising estimates by temporal frequency. At predicted gripper transitions, a common arm correction preserves differences between consecutive commands before clipping. Over **279 replay windows**, CSAR reduces arm mean squared error by **14.85%** relative to the final estimate.

## Quick start

Recompute all seven tables on CPU using only Python and NumPy. The archived [paired outcomes and replay estimates](analysis/data/) are included.

```bash
git clone https://github.com/eugritine/GRIP-VLA.git
cd GRIP-VLA
python -m pip install numpy
python analysis/recompute.py > results.json
python -m unittest discover -s analysis
python -m scripts.evaluate --split heldout --plan
```

The [spectral](weights/spectral.json) and [gripper-conditioned](weights/gripper.json) coefficients are included. The full action checkpoint is kept locally. With PyTorch installed, verify the two heads alone or supply the local checkpoint to verify the complete set.

```bash
python -m scripts.verify_checkpoint
python -m scripts.verify_checkpoint checkpoints/grip-vla.pt
```

**[Run inference with a local checkpoint](docs/experiments.md#local-checkpoint)** &nbsp; · &nbsp; **[Train from demonstrations](docs/experiments.md#training)** &nbsp; · &nbsp; **[Compare components](docs/experiments.md#component-controls)**

## Videos

![Three development episodes with the first and second goals marked under the frames](docs/figures/executions.webp)

The figure shows three development episodes. The videos below show additional executions with synchronized external and wrist cameras.

| Task | First goal reached | Both goals reached | Download |
|:--|:--|--:|--:|
| [Table setting](docs/videos/table-setting.mp4) | Mug on the plate at step 125 | Step 230 | [MP4 · 11.55 s](https://github.com/eugritine/GRIP-VLA/raw/refs/heads/main/docs/videos/table-setting.mp4) |
| [Stove operation](docs/videos/stove-operation.mp4) | Stove switched on at step 82 | Step 239 | [MP4 · 12.00 s](https://github.com/eugritine/GRIP-VLA/raw/refs/heads/main/docs/videos/stove-operation.mp4) |
| [Basket packing](docs/videos/basket-packing.mp4) | Soup can in the basket at step 135 | Step 261 | [MP4 · 13.10 s](https://github.com/eugritine/GRIP-VLA/raw/refs/heads/main/docs/videos/basket-packing.mp4) |

<details>
<summary><strong>LIBERO-10 tasks and initial scenes</strong></summary>

![Ten tasks and their shared phase representation](docs/figures/overview.webp)

</details>

## Dependencies

GRIP-VLA integrates phase memory into the action denoising backbone and introduces visually grounded reference instructions for robust language-conditioned manipulation. The shared backbone parameters are initialized from the [MoDE](https://github.com/intuitive-robots/MoDE_Diffusion_Policy) [LIBERO-10 checkpoint](https://huggingface.co/mbreuss/MoDE_LIBERO_10).

The experiments use [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). [FLOWER](https://huggingface.co/mbreuss/flower_libero_10/tree/a515936412b1b7e25553be073ad15c15a5037785) provides the public comparison checkpoint.

The [setup script](scripts/prepare.py) pins the upstream revisions. The [notices](notices) directory contains the licenses for the MoDE configuration and LIBERO-PRO language material.

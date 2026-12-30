<p align="center">
  <img src="docs/figures/grip-vla.svg" width="100%" alt="GRIP-VLA — Grounded Reference Instructions and Phase Memory for Vision-Language-Action Policies">
</p>

<p align="center">
  <strong>Yuan Luo</strong> · Yichun Li · Tianyu Zhu · Zizheng Li · Lyuwen Huang
  <br>
  Northwest A&amp;F University &nbsp; · &nbsp; Johns Hopkins University
</p>

<p align="center">
  <a href="#videos"><strong>Videos</strong></a> &nbsp; / &nbsp;
  <a href="#results"><strong>Results</strong></a> &nbsp; / &nbsp;
  <a href="#architecture"><strong>Architecture</strong></a> &nbsp; / &nbsp;
  <a href="#quick-start"><strong>Quick start</strong></a> &nbsp; / &nbsp;
  <a href="docs/experiments.md"><strong>Training &amp; evaluation</strong></a> &nbsp; / &nbsp;
  <a href="analysis/README.md"><strong>Analysis</strong></a>
</p>

> **“Put both the alphabet soup and the tomato sauce in the basket.”**

One instruction covers two grasps. After the soup lands in the basket, the words stay the same, but the next reach has to change. **GRIP-VLA** uses two camera views to select a reference instruction and retrieves the current phase of the manipulation from demonstrations.

![Continued MoDE and GRIP-VLA packing the same basket from a matched starting state](docs/figures/rollout.webp)

In this rollout, GRIP-VLA places the soup at step **151** and finishes both placements at step **281**. Continued MoDE places the soup at step 554, leaving 46 steps for the sauce.

## Videos

The three LIBERO-10 rollouts in Figure 5 show how GRIP-VLA completes a second action while keeping the first goal satisfied. Each video shows the external camera on the left and the wrist camera on the right.

| Task | First goal reached | Both goals reached | Download |
|:--|:--|--:|--:|
| [Table setting](docs/videos/table-setting.mp4) | Mug on the plate at step 125 | Step 230 | [MP4 · 11.55 s](https://github.com/eugritine/GRIP-VLA/raw/refs/heads/main/docs/videos/table-setting.mp4) |
| [Stove operation](docs/videos/stove-operation.mp4) | Stove switched on at step 82 | Step 239 | [MP4 · 12.00 s](https://github.com/eugritine/GRIP-VLA/raw/refs/heads/main/docs/videos/stove-operation.mp4) |
| [Basket packing](docs/videos/basket-packing.mp4) | Soup can in the basket at step 135 | Step 261 | [MP4 · 13.10 s](https://github.com/eugritine/GRIP-VLA/raw/refs/heads/main/docs/videos/basket-packing.mp4) |

## Results

### What happens when the instruction changes?

For each of 180 held-out LIBERO-10 starts, the robot receives the original command and a paraphrase in separate episodes. **Both wordings** counts a start only when both episodes succeed.

| Policy | Paraphrase | Original | Both wordings |
|:--|--:|--:|--:|
| [FLOWER](https://huggingface.co/mbreuss/flower_libero_10) | 87.78% | 93.33% | 83.33% |
| [Continued MoDE](https://github.com/intuitive-robots/MoDE_Diffusion_Policy) | 87.78% | 92.78% | 82.22% |
| **GRIP-VLA** | **94.44%** | **96.11%** | **93.89%** |
| Gain over continued MoDE | **+6.67 pp** | **+3.33 pp** | **+11.67 pp** |

GRIP-VLA completes **170 of 180** paraphrased requests and succeeds under both wordings at **169 starts**. Compared with continued MoDE, that is 21 more starts where the robot completes the task either way it is phrased.

<details>
<summary><strong>Paired intervals and results across three training runs</strong></summary>

The table above uses the matched checkpoint pair from the main experiment. We resample tasks together with their paired outcomes in 10,000 bootstrap draws. Differences are in percentage points.

| Outcome | Matched gain and 95% interval | Three-run GRIP-VLA | Three-run continued MoDE |
|:--|--:|--:|--:|
| Paraphrase | +6.67 [1.67, 12.78] | 93.15% | 87.96% |
| Original | +3.33 [0.00, 6.67] | 95.37% | 93.33% |
| Both wordings | +11.67 [6.67, 16.67] | 90.37% | 83.52% |

Across the three runs, GRIP-VLA completes 503 of 540 paraphrased requests. The paired gain is 5.19 points [0.93, 10.74].

</details>

### Where does the gain come from?

In the development split, GRIP-VLA completes **577 of 603 requests**. Of its 57 additional successes over continued MoDE, 51 come from paraphrases. The biggest component effect occurs when the same basket scene supports two different object pairs. Projecting the visual correction raises success from **48/66 to 64/66** on those paraphrases.

<details>
<summary><strong>Component effects and paired 95% intervals</strong></summary>

![Eight component comparisons for the backbone, reference conditioning and action readout](docs/figures/ablation.webp)

The visual and language effects average over the other factor on 308 single-goal requests. The readout comparison uses 60 basket requests for which the supplied and reference embeddings match.

</details>

## Architecture

![GRIP-VLA architecture showing two-view reference selection, four phase readers and conditional spectral action readout](docs/figures/architecture.webp)

| Component | How it works |
|:--|:--|
| [Reference selection](grip_vla/retrieval.py) | The external and wrist cameras vote independently. The policy combines their shared candidates with token and sentence matches. |
| [Visual conditioning](grip_vla/projection.py) | When several goals share a scene, the policy preserves visual changes along the directions that separate successive demonstration phases. |
| [Phase memory](phase/model.py) | Four readers after blocks 3, 6, 9 and 12 retrieve motion and appearance features. Separate heads refine the arm and gripper commands. |
| [Spectral readout](grip_vla/readout.py) | For a matching command in a multi-goal scene, the policy combines five denoising estimates by temporal frequency and adjusts arm motion around gripper transitions. |

### Two grasps, two memory slots

![Camera views, phase assignments and attention weights during the two basket grasps](docs/figures/phase-memory.webp)

Across five demonstrations, slot 2 receives the most attention during the first grasp (**25.8%**). The second grasp shifts the peak to slot 4 (**27.2%**). The robot closes the gripper in both cases, while the retrieved phase identifies which object it is carrying.

## Quick start

Check the held-out evaluation plan with Python 3.10–3.12 and the standard library.

```bash
git clone https://github.com/eugritine/GRIP-VLA.git
cd GRIP-VLA
python -m scripts.evaluate --split heldout --plan
```

The plan contains **396 episodes** per checkpoint. There are 180 original commands, 180 paraphrases and 36 episodes that change the requested goal at shared basket starts.

For training and simulation, install a CUDA build of PyTorch and its matching torchvision package in a fresh environment. Then run the following commands from the repository root.

```bash
python -m pip install -r requirements.txt
python -m scripts.prepare
source env.sh
python -m unittest discover -s tests
python -m unittest discover -s analysis
```

**[Train and evaluate a policy →](docs/experiments.md)** &nbsp; · &nbsp; [Run paired comparisons](scripts/score.py) &nbsp; · &nbsp; [Recompute the tables](analysis/README.md)

## Dependencies

GRIP-VLA integrates phase memory into the action denoising backbone and introduces visually grounded reference instructions for robust language-conditioned manipulation. The shared backbone parameters are initialized from the [MoDE](https://github.com/intuitive-robots/MoDE_Diffusion_Policy) [LIBERO-10 checkpoint](https://huggingface.co/mbreuss/MoDE_LIBERO_10).

The experiments use [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO). [FLOWER](https://huggingface.co/mbreuss/flower_libero_10/tree/a515936412b1b7e25553be073ad15c15a5037785) provides the public comparison checkpoint.

The [setup script](scripts/prepare.py) pins the upstream revisions. The [notices](notices) directory contains the licenses for the MoDE configuration and LIBERO-PRO language material.

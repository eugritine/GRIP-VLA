# Paired results on LIBERO-10

Recompute all seven tables from the [released outcomes](data/) and the
[readout weights](../weights/) on CPU with Python 3.10+ and NumPy. Run
these commands at the repository root.

~~~sh
python analysis/recompute.py > results.json
python -m unittest discover -s analysis
~~~

The JSON report gives unrounded scores. Success differences use percentage
points. Arm error reductions use percentages relative to the specified
estimator. Each interval uses 10,000 paired bootstrap draws.

| Table | Evaluation | Result to check |
|:--|:--|:--|
| 1 | Held-out instructions | 173/180 paraphrases, 162/180 starts with both wordings, 15/18 shared starts with all four requests |
| 2 | Development requests | 579/603 successes, including 369/383 paraphrases |
| 3 | Single-goal visual and language inputs | 263/308 with both supplied inputs, 297/308 with both reference inputs |
| 4 | Shared-scene projection | 50/66 without projection, 66/66 with projection |
| 5 | Closed-loop readout | 55/60 for the last estimate, 58/60 for CSAR |
| 6 | Arm prediction on replayed observations | 14.85% lower mean squared error with CSAR over 279 windows |
| 7 | Reader placements and priors | 1.28% lower arm MSE on original commands with the last two readers compared with the last reader alone |

## Closed-loop comparisons

**Held-out evaluation.** [confirmation.csv](data/confirmation.csv) records
each policy on 396 requests. Each of 180 physical starts has an original
instruction and a paraphrase. At 18 shared starts, two additional requests
change the target objects. The primary paired rates use the initial goal.
A shared start enters the all-four count only when both wordings of both
goals succeed. The bootstrap resamples tasks, keeping each task's starts
and outcomes together. The policy names are `goal_segment` (GRIP-VLA),
`base` (continued MoDE) and `flower`.

**Development evaluation.** [historical.csv](data/historical.csv) pairs
direct language inputs and whole-sentence substitution for two backbones.
[comparators.csv](data/comparators.csv) contains the additional methods.
Each key identifies one request. The three request types are original,
paraphrased and switched. Equivalent inputs at a matched reset share one
execution. CLARE covers three common tasks, so its 187 outcomes are
compared with GRIP-VLA on those requests. The remaining cells are empty.

**Interventions.** [development.csv](data/development.csv) contains full and
memory-off outcomes for every request. For 308 single-goal paraphrases the
prefix "raw" identifies the path retaining the supplied instruction.
"raw_camera" supplies it to vision and uses the reference for the language
value. "raw_value" reverses these roles. "raw_both" uses both supplied
inputs. The original language token remains in place. For 66 shared-scene
paraphrases the comparison switches visual projection off while holding the
language value fixed. The paired_effects section reports the marginal
effects, interaction, memory contrasts and differences between backbones.

**Conditional spectral action readout (CSAR).** [readout.csv](data/readout.csv)
compares the final estimate, discrete cosine transform (DCT) fusion and CSAR
on requests with identical input and reference embeddings in the shared
scene. The final column records the outcome with the mean correction
enabled. These 60 requests cover 40 original commands and 20 goal switches.

Development intervals resample physical starts within each source task,
retaining all requests for each sampled start. The physical and first_views
columns use 12-character digest prefixes. The noise_seed column identifies
the action noise paired across policies.

## Action replay

[readout.npz](data/readout.npz) holds the following arrays for the two
basket tasks. [fusion.py](fusion.py) reconstructs the commands from the
five DDIM estimates, applies the gripper-dependent mean correction at
predicted transitions and clips arm predictions and targets to [−1, 1]
for the MSE calculation.

| Array | Shape | Content |
|:--|:--|:--|
| tape | 5 × 279 × 10 × 7 | Five successive predictions for each window |
| truth | 279 × 10 × 7 | Demonstrated commands |
| labels | 279 × 2 | Task and demonstration index |
| shared | 5 × 10 × 7 | Control weights tied across frequencies |
| draws | 10,000 × 10 | Paired bootstrap indices into sorted task–demonstration pairs |

The replay bootstrap samples five demonstrations with replacement within
each task. Each sampled demonstration contributes all eligible windows
to the ratio of pooled errors. There are 34 windows with a predicted
gripper transition, 39 with a recorded transition and 29 in both groups.

[offline.csv](data/offline.csv) records 50 demonstrations under each of
six reader settings and two wordings. Table 7 averages arm MSE and the
fraction of exact ten-step gripper predictions equally over demonstrations.
Reversal accuracy pools all 153 windows with recorded sign changes.

## Local evaluations

Pass a directory containing the six CSVs in the same format to recompute
local outcomes. The optional readout.npz supplies Table 6. Point --weights
to the folder containing the corresponding spectral.json and gripper.json.
A CSV-only collection yields a null value for Table 6.

~~~sh
python analysis/recompute.py path/to/data --weights path/to/coefficients
~~~

For historical multi-run CSV exports, --seed selects a run. The filter
column is training_seed in confirmation, historical and development,
train_seed in readout, and seed in offline. FLOWER has an empty training
identifier. Supply comparator and replay files matching that run.

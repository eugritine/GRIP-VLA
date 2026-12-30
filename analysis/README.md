# GRIP-VLA table calculations

Run from the repository root with Python 3.10+ and NumPy. The script reads six UTF-8 CSV files from a directory you supply and writes JSON to standard output. The tests create temporary synthetic inputs.

```sh
python -B -m unittest discover -s analysis
python -B analysis/recompute.py DATA_DIRECTORY --seed 243 > results.json
```

Use one training seed per invocation. Supply the matching comparator file for the selected seed. The `table1` through `table6` objects contain unrounded values. Use two decimal places for percentages and four for scaled arm MSE. Differences and paired intervals are in percentage points.

## Input columns

Include a header. Success columns contain `0` or `1`. Use stable identifiers for `key` (request), `physical` (initial state), `first_views` (initial images) and `noise_seed`. A switched goal keeps the same `physical` and source task. Task and source IDs are integers. Extra columns are ignored.

| File | Required columns | Sampling unit |
| --- | --- | --- |
| `confirmation.csv` | `policy training_seed task physical kind first_views noise_seed success` | One policy, start and wording. Each task has the same number of starts. |
| `historical.csv` | `key training_seed source physical kind base phase word_base word_phase goal_segment` | One development request per training seed. |
| `comparators.csv` | `key flower moira dp mtil r2 clare` | One row per historical key. Leave untested CLARE cells empty. |
| `development.csv` | `training_seed key policy task source physical first_views noise_seed success` | One intervention per request in the paired reruns. |
| `readout.csv` | `train_seed physical source kind last dct mean` | One basket request. Each `switch` has a matching `clean` request. |
| `offline.csv` | `seed wording condition task demo windows mse n_exact n_reversal n_reversal_exact` | One demonstration per wording and replay configuration. |

## Reading the output

- **Table 1** pairs `clean` and `pro` at each start. Policies are `goal_segment` (GRIP-VLA), `base` (continued MoDE) and `flower` (public checkpoint, empty training seed). The joint outcome requires both successes.
- **Table 2** groups development requests by `clean`, `plus` and `switch`. The comparator keys correspond to FLOWER, MoIRA, Diffusion Policy, MTIL, R2-Diff and CLARE. The `matched_grip` result uses only CLARE's evaluated requests. The columns `phase`, `word_base` and `word_phase` support backbone contrasts with direct input and whole-sentence substitution.
- **Tables 3 and 4** pair each `full` run with `no_memory`. For single-goal comparisons include `raw_both`, `raw_camera` and `raw_value`. The suffix identifies the path that retains the supplied sentence. The other path uses the reference. For projection comparisons include `no_projection` instead. Table 4 groups results by target task ID.
- **Table 5** compares the final estimate (`last`), spectral fusion (`dct`) and fusion with mean correction (`mean`). Joint goal success uses the subset of starts with a goal switch.
- **Table 6** pairs `canonical` and `rewrite` for each task and demonstration. Four-reader configurations are `uniform`, `support_only`, `vision_only` and `full`. The `last_two` and `last_only` controls retain both priors. Supply unscaled mean squared error and exact gripper counts. The script averages MSE and exact grip rates equally across demonstrations. Reversal accuracy pools exact matches over reversal windows and is null when no reversals occur.

Each paired bootstrap uses 10,000 draws with random seed 242. Table 1 resamples whole tasks and uses ordered draws 250 and 9,750. Development effects resample physical starts within each source task, retain all requests for each draw and use NumPy's 2.5th and 97.5th percentiles. Keep physical identifiers consistent to reproduce the ordering of draws.

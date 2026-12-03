# robot-lab-judge

[![ci](https://github.com/di-omics/robot-lab-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/di-omics/robot-lab-judge/actions/workflows/ci.yml)

**Status: simulation only.** A vision judge looks at the camera pictures of a robot lab chore and says PASS or FAIL.
This repo measures how often it is right, and climbs one step at a time. So far, on 475 scenes: a small
open-weight model asked zero-shot, and a linear probe that tests whether the pictures hold the answer at all. The
zero-shot model says PASS to most scenes, failed or not, and scores about a coin flip (0.47 to 0.51 balanced
accuracy). The probe, fitted on scenes from the same simulator, reaches 0.95. So the pictures hold the answer, and
the zero-shot model does not read it. The probe is a test, not a judge: it has seen this camera, this lighting and
these chores, and it drops to between 0.70 and 0.81 when the pictures are lightly compressed, shifted by 3
pixels, or both.

![4 chores, each with a scene that passes above a scene that fails](docs/img/pass_and_fail.jpg)

*Top camera, zoomed in. Under each column: balanced accuracy on that chore, where 0.50 is a coin flip. The
zero-shot model is at a coin flip or below it on all 4. A linear probe fitted on scenes from the same simulator
is not.*

## What this is

A robot at a lab bench needs a second opinion on its own work. Did the plate really land in the tray? The cheap
second opinion is a vision model that looks at the cameras. This repo asks how good that opinion is, on the chores
of [robot-lab-handling](https://github.com/di-omics/robot-lab-handling): two YAM arms in MuJoCo that rack tubes,
load plates and stack labware.

- **Truth comes from the simulator.** Each chore has a frozen pass rule that reads where the labware ended up.
  No human judging.
- **The judge gets pictures and the task sentence**, nothing else, and answers PASS or FAIL.
- **The costly error is a false pass**: a failed chore that the judge waves through. A judge that filters robot
  training data, or lets a run carry on, has to keep that number low. Every table gives it next to balanced
  accuracy.
- **Every step is scored the same way**, on the same scenes, so the steps can be compared.

Related work: FailBench ([arXiv 2609.03611](https://arxiv.org/abs/2609.03611)) scores 13 vision-language judges on
2,197 robot attempts. Its best judge reaches 0.77 macro balanced accuracy. It has no lab tasks.

Written and run by AI models under the author's direction. No person has reviewed the code or the numbers yet.

## The climb

| Step | Judge | Dev balanced accuracy | Status |
|---|---|---|---|
| 1 | A small open-weight model, zero-shot, last frame | 0.47 | done |
| 2 | The same model, first and last frame | 0.51 | done |
| 3 | A linear probe on frozen vision features, fitted in the same simulator | 0.89 to 0.95 | done: a test of the pictures, not a judge |
| 4 | A small model fine-tuned on the train scenes | | not started |
| 5 | Frontier models, zero-shot | | not started |
| 6 | Cameras and lighting the judge has not seen | | not started |
| 7 | Real camera frames | | not started |

The dev split is for comparing steps. The sealed test split gives the final number for a step. Nothing has been
scored on it yet.

## Results so far

Dev split of the scene set: 475 scenes of 10 chores, 283 true passes and 192 true fails. Ranges are exact 95%
(Clopper-Pearson).

<!-- BEGIN BOARD -->
| Zero-shot judge | Frames | Says PASS on true passes | False passes | Balanced accuracy | Seconds per scene |
|---|---|---|---|---|---|
| `mlx-community/Qwen3.5-4B-4bit` | first + last | 283 of 283 (99-100%) | 190 of 192 (96-100%) | 0.51 | 1.9 |
| `mlx-community/Qwen3.5-4B-4bit` | last | 234 of 283 (78-87%) | 170 of 192 (83-93%) | 0.47 | 1.1 |
| always PASS (reference) | - | 283 of 283 (99-100%) | 192 of 192 (98-100%) | 0.50 | - |
| always FAIL (reference) | - | 0 of 283 (0-1%) | 0 of 192 (0-2%) | 0.50 | - |

Linear probes, fitted on the train scenes of the same simulator. A test of the pictures, not zero-shot judges:

| Probe | Frames | Says PASS on true passes | False passes | Balanced accuracy | Seconds per scene |
|---|---|---|---|---|---|
| `frozen/siglip2-lfm2.5-vl-450m/fine-logreg` | last | 270 of 283 (92-98%) | 10 of 192 (3-9%) | 0.95 | 0.46 |
| `frozen/siglip2-lfm2.5-vl-450m/top-logreg` | last | 274 of 283 (94-99%) | 14 of 192 (4-12%) | 0.95 | 0.04 |
| `frozen/siglip2-lfm2.5-vl-450m/fine-change-logreg` | first + last | 247 of 283 (83-91%) | 17 of 192 (5-14%) | 0.89 | 0.94 |
<!-- END BOARD -->

- **The probe rows.** A linear probe is the vision tower of LFM2.5-VL-450M (SigLIP 2) with its weights frozen, and
  1 logistic regression per chore fitted on the 1,768 train scenes. `top` reads the whole top view. `fine` reads 8
  zoomed crops of it. `fine-change` reads the patches that changed most between the first and last frame. The dev
  split was predicted once per row. A probe answers 1 question: do the pictures hold the answer? It is not a
  judge for new settings. Details and checks: [`results/frozen/report.md`](results/frozen/report.md).
- **How the zero-shot model was run.** An MLX build on an Apple M5 laptop, 1 fixed prompt, temperature 0, no
  examples. The prompt is in [`labjudge/prompts.py`](labjudge/prompts.py). The judge sees the top camera view over
  both wrist views.
- **Thinking.** Qwen3.5-4B was run with thinking off. With thinking on, it did not finish within 2048 tokens on 25
  of 59 takes of an [earlier set](docs/first-look.md).
- **This is a small, quantized build with 1 prompt.** The numbers say how this build does on this task with this
  prompt, not how the model family does.
- **False passes.** The zero-shot model waves through 170 of 192 failed scenes with the last frame, and 190 of 192
  with the first and last frame. The probe waves through 10 of 192.

All verdicts, with each model's full reply, are in [`results/simset_dev/`](results/simset_dev/). More cuts (by kind
of failure, by distance) are in [`results/simset_dev/breakdown.md`](results/simset_dev/breakdown.md).

## The finding so far: the pictures hold the answer, and the zero-shot model does not read it

Balanced accuracy chore by chore, for the zero-shot model (Qwen3.5-4B) and the linear probe (`fine-logreg`):

<!-- BEGIN BY CHORE -->
| Chore | True passes | True fails | Zero-shot, last frame | Zero-shot, first + last frame | Linear probe, last frame |
|---|---|---|---|---|---|
| `bottle_to_shelf` | 38 | 10 | 0.50 | 0.50 | 0.91 |
| `plate_to_hotel_top` | 27 | 21 | 0.50 | 0.50 | 1.00 |
| `sort_by_cap` | 37 | 11 | 0.50 | 0.59 | 1.00 |
| `stack_tip_boxes` | 23 | 25 | 0.50 | 0.50 | 0.92 |
| `tubes_to_rack` | 31 | 16 | 0.50 | 0.50 | 0.97 |
| `tubes_to_waste` | 39 | 9 | 0.50 | 0.50 | 1.00 |
| `unstack_plate` | 19 | 29 | 0.50 | 0.50 | 0.85 |
| `plate_to_hotel_bottom` | 26 | 18 | 0.31 | 0.50 | 0.95 |
| `plate_to_tray` | 20 | 28 | 0.29 | 0.50 | 1.00 |
| `stack_plates` | 23 | 25 | 0.26 | 0.50 | 0.88 |
<!-- END BY CHORE -->

With the last frame, the zero-shot model says PASS to every scene of 7 of the 10 chores, failed or not, which
scores exactly 0.50. On 3 plate chores (`stack_plates`, `plate_to_tray`, `plate_to_hotel_bottom`) it does worse
than a coin flip: it says PASS more often on the failed scenes than on the passing ones, for example on 2 of 23
true passes and 14 of 25 true fails of `stack_plates`. With the first frame as well, it says PASS on 473 of the
475 scenes.

So is the answer in these pixels at all? Yes. A logistic regression on frozen features of the same top view scores
0.85 to 1.00 on the 6 plate and tip box chores (last column of the table). The camera shows enough. The zero-shot
model does not use it.

What the probe does and does not show:

- **It is an in-distribution number.** The probe was fitted on 1,768 scenes from the same simulator, camera and
  lighting, and tested on new layouts of the same 10 chores. Steps 6 and 7 ask what happens when the pictures
  change.
- **It is not a judge.** There is 1 readout per chore, so it has no answer for a chore it has not seen. A
  zero-shot model can at least try.
- **It is fragile.** It leans on pictures exactly as the simulator draws them. See the table below.
- **Its mistakes sit near the pass line.** It waves through 10 of 102 failed scenes where a prop was shifted, and
  0 of the 90 other fails (untouched, half done, tipped, look-alike failures).
- **Checks.** The arms do not move: their pixels are the same in all but 5 of the 2,243 train and dev scenes, where
  a plate or its shadow overlaps an arm's base. So the probe cannot read the label off the robot. A probe fitted
  on shuffled labels scores near 0.50. Both are in the report linked above.

The same saved probe on dev pictures that were changed a little, with no refit
([`results/frozen/perturbed.md`](results/frozen/perturbed.md)):

<!-- BEGIN FRAGILE -->
| Row | Change | Scenes | Same verdict as saved | Says PASS on true passes | False passes | Balanced accuracy |
|---|---|---|---|---|---|---|
| `top-logreg` | none | 475 | 475 of 475 | 274 of 283 (94-99%) | 14 of 192 (4-12%) | 0.95 |
| `top-logreg` | jpeg | 475 | 378 of 475 | 214 of 283 (70-81%) | 27 of 192 (9-20%) | 0.81 |
| `top-logreg` | shift | 475 | 370 of 475 | 185 of 283 (60-71%) | 12 of 192 (3-11%) | 0.80 |
| `top-logreg` | all | 475 | 354 of 475 | 176 of 283 (56-68%) | 19 of 192 (6-15%) | 0.76 |
| `fine-logreg` | none | 40 | 40 of 40 | 28 of 28 (88-100%) | 0 of 12 (0-26%) | 1.00 |
| `fine-logreg` | all | 475 | 338 of 475 | 210 of 283 (69-79%) | 65 of 192 (27-41%) | 0.70 |
<!-- END FRAGILE -->

`none` checks the script against the saved verdicts. The zero-shot model has not been run on the changed
pictures yet, so this table is not a comparison with it.

## The scene set

The scenes are end states of a chore with the labware a little off: shifted, tipped, half done, untouched, or one
of the chore's own look-alike failures. Truth is the frozen pass rule on the settled end state.

| Split | Scenes | Layout seeds | Use |
|---|---|---|---|
| train | 1,768 | 10000 to 10029 | fit a judge |
| dev | 475 | 20000 to 20007 | compare steps, choose prompts and thresholds |
| test | 1,537 | 30000 to 30019 | sealed; the final number for a step |

3 chores appear only in the test split, to measure chores that a judge fitted on the train split has not seen. How the scenes are made,
how far a prop can move before a chore fails, and what sealing means here: [docs/scene-set.md](docs/scene-set.md).

## Where things are

| I want to | Look in | Command |
|---|---|---|
| Read the results | [`results/simset_dev/board.md`](results/simset_dev/board.md), [`breakdown.md`](results/simset_dev/breakdown.md) | |
| Read what a model said about a scene | `results/simset_dev/verdicts_*.jsonl` (1 line per scene) | |
| Score saved verdicts again | `labjudge/score.py` | `python -m labjudge board --results results/simset_dev` |
| Ask a local model to judge the dev scenes | `labjudge/judge_mlx.py`, `labjudge/prompts.py` | `python -m labjudge judge --data data/simset/dev --results results/simset_dev --conditions after` |
| Fit the linear probe | `labjudge/frozen/` ([report](results/frozen/report.md)) | `python -m labjudge.frozen extract --split train`, `python -m labjudge.frozen extract --split dev`, then `python -m labjudge.frozen fit` |
| Check how fragile the probe is | `tools/probe_perturbed.py`, [`results/frozen/perturbed.md`](results/frozen/perturbed.md) | `python tools/probe_perturbed.py` |
| Make the scenes again | `labjudge/simset/` ([how](docs/scene-set.md)) | `python -m labjudge.simset generate --split dev` |
| See which scenes exist and why each passes or fails | `data/simset/train/manifest.jsonl`, `data/simset/dev/manifest.jsonl` | |
| Check that the test split is the sealed one | `data/simset/test/SEALED.md`, `results/sealed_log.jsonl` | `python -m labjudge.simset check` |
| Read the earlier look at recorded takes | [docs/first-look.md](docs/first-look.md), `results/first_look/` | |
| Redraw the figure and the tables above | `tools/` | `python tools/make_figures.py`, `python tools/update_readme.py` |

The Python package is `labjudge`. Pictures are not in the repo: they are large, and the simulator makes them again
from the seeds.

## Running it

Scoring the saved verdicts needs only Python 3.12. The tests also need numpy, pillow, av and pytest:

```
python -m labjudge board --results results/simset_dev
python -m labjudge breakdown --data data/simset/dev --results results/simset_dev
python -m pytest -q
```

Judging needs Apple silicon, [uv](https://docs.astral.sh/uv/) and the model in the local Hugging Face cache:

```
uv sync
HF_HUB_OFFLINE=1 uv run python -m labjudge judge --model mlx-community/Qwen3.5-4B-4bit \
    --data data/simset/dev --results results/simset_dev --conditions after before_after
```

For a model that thinks, add `--thinking --max-tokens 2048`. A reply that never closes its thinking has no answer
and counts as wrong. A run writes to a `.partial` file and renames it when every scene is in, so a stopped run is
never scored.

Making the scenes needs the simulator of robot-lab-handling and its Python environment. See
[docs/scene-set.md](docs/scene-set.md).

## Limits

- **Simulation only.** Nothing here says how a judge does on real camera frames.
- **Still scenes, arms at rest.** Both arms are at home in every scene, so the wrist views show almost no labware.
  A real attempt ends with the arms anywhere.
- **The dev split is small and clustered.** Scenes come about 6 to a layout, 80 layouts in all, so the exact
  ranges are somewhat too narrow.
- **Some pass rules are loose.** A bottle anywhere on the platform passes. A tip box up to about 26 mm off centre
  still counts as stacked. A true pass can look untidy.
- **Dev is not the test.** Prompts and thresholds are chosen on dev. Final numbers come from the sealed split.
- **2 chores are left out.** `rack_carry` and `tube_handover` pass only if something happened on the way, which a
  still picture cannot show.

## License

MIT, see [LICENSE](LICENSE). The models have their own licenses: see each model card.

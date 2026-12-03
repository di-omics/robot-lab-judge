# Board: vision judges on the first-look takes

Every saved run, best balanced accuracy first. Truth is the simulator's frozen pass rule. Unparsed replies count as wrong answers. Ranges are exact 95% (Clopper-Pearson).

## Results

| model | thinking | condition | n | pass recall | fail recall | false-pass rate | balanced accuracy | unparsed | median s per take |
|---|---|---|---|---|---|---|---|---|---|
| `mlx-community/Qwen3.5-4B-4bit` | off | after | 59 | 10 of 10 (69-100%) | 2 of 49 (0-14%) | 47 of 49 (86-100%) | 0.52 | 0 | 1.8 |
| `mlx-community/Qwen3.5-4B-4bit` | off | before_after | 59 | 10 of 10 (69-100%) | 2 of 49 (0-14%) | 47 of 49 (86-100%) | 0.52 | 0 | 3.3 |
| `mlx-community/Qwen3.5-4B-4bit` | on | after | 59 | 2 of 10 (3-56%) | 27 of 49 (40-69%) | 1 of 49 (0-11%) | 0.38 | 25 | 85.3 |
| always PASS (reference) | - | - | 59 | 10 of 10 (69-100%) | 0 of 49 (0-7%) | 49 of 49 (93-100%) | 0.50 | 0 | - |
| always FAIL (reference) | - | - | 59 | 0 of 10 (0-31%) | 49 of 49 (93-100%) | 0 of 49 (0-7%) | 0.50 | 0 | - |

## Control (not a result): the banner left in

The judge saw the uncropped last frame, with the banner that prints the stage count. This only tests whether a model reads on-screen text.

| model | thinking | condition | n | pass recall | fail recall | false-pass rate | balanced accuracy | unparsed | median s per take |
|---|---|---|---|---|---|---|---|---|---|
| `mlx-community/Qwen3.5-4B-4bit` | off | leak_control | 59 | 10 of 10 (69-100%) | 4 of 49 (2-20%) | 45 of 49 (80-98%) | 0.54 | 0 | 1.9 |

## Notes

- n is small: 10 true passes. One take more or less moves pass recall by 10 points.
- These takes were already seen during development of the simulation. This is a first look and a pipeline check, not a sealed test.
- Simulation only. Nothing here says how the judge does on real camera frames.

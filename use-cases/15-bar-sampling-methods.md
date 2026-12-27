# Use case 15: Learn from the bars where something happened

**Skill:** [`bar-sampling-methods`](../skills/bar-sampling-methods/SKILL.md)
**Input:** [`examples/bar-sampling-methods.json`](../examples/bar-sampling-methods.json) (synthetic, made by [`examples/generate.py`](../examples/generate.py))

## Situation

A researcher has **1,500 hourly bars** and wants a sample for labelling and model fitting. The data is synthetic: a random walk (0.2% per bar) with **eight planted moves** of about 2.5% over 5 bars, four up and four down, at known bars. These are the moments a strategy should act on.

## Ask Claude

> Use bar-sampling-methods on the closes in log terms: a CUSUM filter at 1.5%, a threshold grid, and every 10th bar as a baseline.

```text
python3 -I skills/bar-sampling-methods/scripts/sampling.py < examples/bar-sampling-methods.json
```

## What the helper reports

| | CUSUM, h = 1.5% | Every 10th bar |
|---|---:|---:|
| Observations kept | **52** (25 up, 27 down) | 150 |
| Bars between them | min 3, median 25, max 71 | 10 |

**Threshold grid**

| h | 0.5% | 1.0% | 1.5% | 2.0% | 3.0% |
|---|---:|---:|---:|---:|---:|
| Events | 237 | 90 | 52 | 35 | 18 |

**Compared with the planted moves** (computed separately, using each planted move's first 10 bars):

| | CUSUM | Every 10th bar |
|---|---:|---:|
| Planted moves with an observation | **8 of 8**, all in the right direction | 8 of 8 |
| Observations inside planted moves | **13 of 52 (25%)** | 8 of 150 (5.3%) |

The planted windows cover 80 of the 1,500 bars, 5.3% of the time.

## How to read it

- **CUSUM concentrates the sample where things happen.** A quarter of its events fall inside the planted moves, which take up 5% of the time: almost five times the share of evenly spaced sampling, with a third as many observations.
- **Most events are still noise.** A random walk with 0.2% steps regularly drifts 1.5% from its last reset level, so 39 of the 52 events are not planted moves. The filter finds moves of size h; it does not know which ones matter. That is the job of the labels and the model.
- **The threshold sets the sample size.** Events fall from 237 to 18 as h goes from 0.5% to 3%. Choose h from the event rate you need before looking at strategy results, and count every h you tried as a trial (`selection-bias-check`).
- **Events can sit close together** (minimum 3 bars apart). Labels that span more bars than that will overlap; purge them in cross-validation (`point-in-time-audit`).

**Conclusion to report:** "CUSUM at 1.5% on log closes keeps 52 of 1,500 bars (25 up, 27 down), median spacing 25 bars. It caught all eight planted moves, and 25% of its events fall inside them, against 5.3% for every-10th-bar sampling. The threshold was fixed from the target event rate before any strategy test."

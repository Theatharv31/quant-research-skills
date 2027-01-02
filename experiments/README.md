# Experiments

Simulations behind the use cases. Unlike the skills' helpers, these need numpy. They call the helpers for the parts the skills cover.

| Script | Use case | What it tests |
|---|---|---|
| [`cpcv_vs_walk_forward.py`](cpcv_vs_walk_forward.py) | [24](../use-cases/24-cpcv-vs-walk-forward.md) | Whether choosing the best of 55 models by CPCV gives a less optimistic estimate than choosing by walk-forward, in three scenarios with a known truth |

```text
python3 experiments/cpcv_vs_walk_forward.py 200 > out.json
```

It takes about two minutes on two CPU cores. Results are deterministic (fixed seeds). The script writes `pbo_input_A0.json` (the first no-signal repeat's PBO input) to the current directory.

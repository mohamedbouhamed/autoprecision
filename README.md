# AutoPrecision

A PyTorch research prototype for choosing weight precision under a storage budget.

## WikiText-2 replication

At the same packed MLP budget, gradient weighting beat the geometric mean of
five random allocations on both models. The simpler mean squared error (MSE)
criterion was competitive and needs no backward pass. The paired 95% bootstrap
intervals for gradient versus MSE include zero for both models.

| Model | MLP MB | Random PPL | MSE PPL | Gradient PPL | Gradient vs random |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M | 54.52 | 41.73 | 37.83 | 37.54 | −10.05% |
| Qwen2.5-0.5B | 215.73 | 28.78 | 27.05 | 27.10 | −5.84% |

Each model was scored on 2,032 next-token predictions from WikiText-2 raw.
Unpacking on every forward slowed single-token CPU decoding on this Mac.
The storage figures describe packed MLP matrices and scales only.

[Research note and Pareto plots (French)](paper/autoprecision.pdf) ·
[Reproduce the runs](docs/wiki.md) · [Empirical frontiers](results/frontier.json)

## First study on Tiny Shakespeare

On SmolLM2-135M, a gradient-weighted allocation reduced perplexity by **10.94%**
relative to the geometric mean of five random allocations at equal MLP storage.
The comparison covers 4,080 held-out next-token predictions on Tiny Shakespeare.

| Precision selection | Packed MLP bytes | Perplexity ↓ |
| --- | ---: | ---: |
| Original checkpoint decoded to FP32 | — | 37.94 |
| Uniform INT8 | 84,602,880 | 38.09 |
| Gradient-weighted | 54,521,856 | **40.80** |
| Absolute error | 54,521,856 | 41.80 |
| First and last projections | 54,521,856 | 42.40 |
| Random, geometric mean | 54,521,856 | 45.81 |
| Relative error | 54,521,856 | 47.61 |
| Uniform INT4 | 44,789,760 | 48.73 |

The gradient method improved on the random reference in all 16 windows.
Two other calibration passages gave 40.96 and 40.98. The paired 95% bootstrap
interval for the first passage's relative improvement was 9.97–11.89%.
This is a single-model pilot. Evaluation uses decoded FP32 weights.

[Reproduce the benchmark](docs/protocol.md) · [Raw scores and assignments](results/smollm.json) · [Fiche pour l’oral](docs/oral.md)

## Run locally

With Python 3.10+ in a virtual environment, run

```sh
python -m pip install -e '.[dev]'
pytest -q
python examples/compare.py
```

## Synthetic scale-search experiment

Three independent 64 × 128 Gaussian weight matrices receive synthetic inputs.
Every sixteenth input channel is amplified by 1, 5 or 25 depending on the layer.
Each layer uses 256 calibration rows and 256 separate evaluation rows.
The table reports the mean of three output MSEs against FP32. Seed 42,
CPU, Python 3.14.5 and PyTorch 2.16.0.

| Choices in layer order | Buffer bytes | Held-out MSE |
| --- | ---: | ---: |
| RTN4 × 3 | 13,056 | 0.217519 |
| AWQ-style INT4 × 3 | 14,592 | 0.0945479 |
| RTN8 × 3 | 25,344 | 0.000673917 |
| FP16 × 3 | 49,152 | 0.000000687 |
| RTN4, AWQ-style INT4, RTN8 | 17,664 | 0.0139973 |

With 18,000 bytes available, the allocator spends eight bits on the projection
with the strongest outliers. The four-bit approaches have different storage costs
because channel scales are stored explicitly.

## Method and scope

- `calibrate` uses symmetric groupwise rounding with FP32 scales. INT4 packs
  two codes per byte. The default group size is 128.
- Following [Lin et al., AWQ, section 3](https://arxiv.org/abs/2306.00978),
  the scale search raises mean absolute input activations to powers from
  0 to 1 in steps of 0.05. It rescales weight columns and inversely scales
  inputs. This variant omits clipping and scale fusion.
- `allocate` keeps the lowest calibration error for each attainable size,
  then discards options dominated by cheaper plans. It minimizes additive
  layer errors, a proxy for end-to-end quality. The frontier can grow large.
- Storage includes padding and scales. Forward passes reconstruct dense weights.
  Peak memory remains unmeasured.

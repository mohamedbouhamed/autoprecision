# AutoPrecision

A PyTorch research prototype for choosing weight precision under a storage budget.
The current unit of experimentation is a bias-free linear projection.

## Run locally

With Python 3.10+ in a virtual environment, run

```sh
python -m pip install -e '.[dev]'
pytest -q
python examples/compare.py
```

## First experiment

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
  Peak memory, inference speed and language model quality remain unmeasured.

## Next experiments

1. Capture projection inputs on a small pretrained Qwen model and evaluate
   perplexity on a disjoint text split. Compare against uniform precision at
   matched storage, then repeat on Llama.
2. Study clipping, group size and calibration sample count. Add a GPTQ baseline.
3. Add model conversion, checkpoint round trips, and backend-specific runtime
   benchmarks before making deployment claims.

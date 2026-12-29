# WikiText-2 protocol

From the repository root, install the benchmark extra. The two downloads use
pinned Hugging Face revisions, except the checksum-verified Shakespeare text
used only by the earlier study. Skip the first download if SmolLM2 is cached.

```sh
python -m pip install -e '.[dev,benchmark]'
sh benchmarks/download.sh
sh benchmarks/wiki.sh
python -m benchmarks.wiki smollm
python -m benchmarks.wiki qwen
python -m benchmarks.frontier
```

The local run used Python 3.14.5, PyTorch 2.16.0, Transformers 4.57.3 and
DuckDB 2.0.1, with four PyTorch CPU threads and eager attention. Run each
model in its own process. JSON files contain the per-window negative log
likelihoods, exact promoted projections, payload bytes and individual timings.
Re-running replaces those files. The tests check that the saved summary agrees
with both raw runs.

## Evaluation

Read [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
rows in file order, joining them with two newlines. Calibrate on the first
256 tokens of train. Divide the test text into 16 equal character spans and
tokenize 4,096 characters from each start without special tokens. Score the
first 128 tokens with fresh context, giving 16 × 127 predictions. This small
sample is not the full WikiText-2 benchmark. Model-specific tokenizers can
cover different amounts of text. Compare methods within each model.

Apply the [previous sensitivity scores](protocol.md) to the gate, up and down
projections of all MLPs. Quantize in groups of 64 with FP32 scales. Promote
the top floor(n × f) matrices to INT8 for f in {0, 0.25, 0.5, 0.75, 1}.
Compare at the quarter budget against absolute error, relative error and
five independent Python random samples without replacement, seeds 0–4.
The paired bootstrap uses the previous protocol, conditional on those five
draws. The frontier keeps a result only if no other measured allocation
uses equal or fewer bytes with equal or lower perplexity and at least one
strict improvement. Duplicate points are represented once.

## INT4 controls

- RTN uses nearest rounding and corresponds to zero promoted matrices.
- The [AWQ-inspired](https://arxiv.org/abs/2306.00978) variant chooses the
  exponent in {0, 0.25, 0.5, 0.75, 1} independently per matrix. It counts
  nontrivial channel scales and folds their inverse into decoded FP32 weights
  for evaluation. No clipping or graph fusion.
- The [GPTQ variant](https://arxiv.org/abs/2210.17323) uses the Gram matrix
  of original calibration inputs, damping at 1% of the mean diagonal, inverse
  Cholesky error propagation, natural column order and fixed symmetric scales.
  Error updates cross group boundaries. There is no sequential recalibration
  of downstream layers. Both baselines are local variants, not official runs.

## Timing

Batch size one, 32 tokens of untimed prefill, then six single-token forwards
using the KV cache and identical teacher-forced tokens. Exclude one warm-up and
report reciprocal median seconds per token over three runs. Compare original
FP32, mixed weights decoded once to FP32, and mixed weights unpacked on every
forward. No fused kernels. This microbenchmark excludes sampling and text
processing. Storage counts only candidate MLP buffers. Additional copies
remain resident during measurement, so process memory would be misleading.

## Rebuild the French research note

Run `python paper/figures.py` from the repository root and then
`cd paper && tectonic autoprecision.tex`. Figures use the results JSON directly.
Tables and interpretation describe the recorded run. Check these manually if
replacing benchmark results.

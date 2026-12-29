# Does local error predict language model quality?

The experiment varies only which 22 of 90 MLP projections get eight bits.
The other 68 get four. All projections contain 884,736 weights, divisible into
groups of 64 without padding. Each group has a 4-byte scale. Attention,
embeddings, normalization and the tied output head are untouched.

## Reproduction

Run from the project root with Python 3.10+ and curl. The download is about
275 MB. No Hugging Face login or external inference service is required.

```sh
python -m pip install -e '.[dev,benchmark]'
sh benchmarks/download.sh
python -m benchmarks.smollm
python -m benchmarks.report
```

The script pins the [SmolLM2-135M checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2)
and verifies the checksum of [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
The first 256 tokens calibrate the scores. Evaluation uses 16 separate windows
of 256 tokens spaced 30,000 characters apart starting halfway through the file.
Each window starts with a fresh context. Perplexity is the exponential of mean
next-token negative log likelihood over 4,080 predictions. Lower is better.

## Scores

For an original projection output y, let d be the change when only its weights
are rounded to the nearest quantization level. All projections receive their
original inputs during calibration. For each precision we calculate

- Absolute error, mean(d²).
- Relative error, mean(d²) / max(mean(y²), 1e-12).
- Gradient score, sum((d × g)²), where g is the derivative of calibration
  cross-entropy with respect to y, obtained in one backward pass.

The gradient score weights perturbations by local task sensitivity. Squaring
each product ignores cancellation and interactions. It is a heuristic.
Equal upgrade costs make the optimal additive allocation equivalent to sorting
by score reduction from four to eight bits. The test suite verifies this.

Five shuffled assignments use seeds 0 through 4. The reference random PPL is
the geometric mean across seeds. For each passage, subtract the mean random
loss from the method's loss. Bootstrap these 16 paired differences 10,000 times
(seed 42), exponentiate their means and subtract one for fractional PPL change.
Intervals describe passage variation conditional on these allocations and this
calibration sample. They exclude variation across models, seeds and corpora.

For scoring we decode packed weights to FP32. Bytes count the packed MLP
buffers only. No inference throughput, peak RAM or full checkpoint compression
is inferred. The benchmark uses symmetric rounding throughout, without the
optional AWQ-style scale search, to isolate allocation.

## Exploratory follow-up

After inspecting the first results, we added two checks on the same evaluation
windows. These are exploratory comparisons. For a new confirmatory experiment
use fresh data. The gradient score is recomputed for two other 256-token
calibration passages starting at character offsets 100,000 and 200,000.
The packed candidates are identical because rounding is independent of the
calibration data. A positional control protects the first and last 11 MLP
projections in model traversal order, with no backward pass.

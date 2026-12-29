# TorchAO discovery regression

Local proposal for [pytorch/ao#4577](https://github.com/pytorch/ao/issues/4577).
No pull request has been submitted. The missing optional library should raise
ImportError so package discovery can skip it. Existing failures when loading
a present library remain visible.

The regression test uses the upstream loader in isolation with missing operators
and a simulated missing library. On macOS the original raised RuntimeError and
the patched test passed. No Windows XPU or full TorchAO suite was run.

In a clean TorchAO checkout, apply the patch with git apply and run
`python -m pytest -q test/experimental/test_mps_discovery.py`.

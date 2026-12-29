"""Offline integration test using a miniature, randomly initialized Llama."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from benchmarks import smollm  # noqa: E402


def test_profile_and_allocation(monkeypatch):
    torch.manual_seed(17)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        )
    ).eval()
    layers = [
        m
        for name, m in model.named_modules()
        if ".mlp." in name and isinstance(m, torch.nn.Linear)
    ]
    inputs = torch.randint(0, 64, (3, 16))
    before = smollm.evaluate(model, inputs[1:])
    choices = smollm.profile(model, inputs[:1], layers)
    assert smollm.evaluate(model, inputs[1:]) == before
    assert all(p.grad is None for p in model.parameters())
    monkeypatch.setattr(smollm, "N_HIGH", 2)
    plans = dict(smollm.plans(choices))
    assert len(plans) == 10
    for name, bits in plans.items():
        if name not in ("int4", "int8"):
            assert bits.count(8) == 2
            assert bits.count(4) == 4
    for metric in smollm.METRICS:
        scores = [c[4][1][metric] - c[8][1][metric] for c in choices]
        selected = [i for i, b in enumerate(plans[metric]) if b == 8]
        assert set(selected) == set(sorted(range(6), key=scores.__getitem__)[-2:])

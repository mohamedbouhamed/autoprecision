"""Three independent bias-free projections, with a held-out evaluation split."""

import torch
from torch.nn.functional import mse_loss

from autoprecision import Option, allocate, calibrate

torch.manual_seed(42)
torch.set_num_threads(1)
layers = []
errors = []
for i, amplitude in enumerate((1, 5, 25)):
    w = torch.randn(64, 128) / 128**0.5
    x = torch.randn(512, 128)
    x[:, ::16] *= amplitude
    train, test = x.chunk(2)
    options = []
    errors.append({})
    for name, bits, steps in [
        ("rtn4", 4, 0),
        ("awq4", 4, 20),
        ("rtn8", 8, 0),
        ("fp16", 16, 0),
    ]:
        module, loss = calibrate(w, train, bits, steps=steps)
        options.append(Option(name, module.nbytes, loss))
        errors[i][name] = mse_loss(module(test), test @ w.T).item()
    layers.append(options)

for plan in [*zip(*layers), allocate(layers, 18000)]:
    names = [o.name for o in plan]
    size = sum(o.nbytes for o in plan)
    mse = sum(row[name] for row, name in zip(errors, names)) / len(plan)
    print(f"{' '.join(names):18} {size:5} bytes   held-out MSE {mse:.6g}")

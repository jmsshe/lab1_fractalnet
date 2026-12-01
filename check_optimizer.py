"""Независимые числовые проверки выбранной версии AdaSmoothDelta."""

import copy
import json
import math
from pathlib import Path

import torch

from adasmoothdelta import AdaSmoothDelta


def main():
    parameter = torch.nn.Parameter(torch.tensor([0.3], dtype=torch.float64))
    optimizer = AdaSmoothDelta([parameter])
    # Независимый скалярный эталон без tensor-операций оптимизатора.
    x, v, u, signed, absolute = 0.3, 0.0, 0.0, 0.0, 0.0
    for gradient in [2.0, -1.0, 0.0, 0.1, -3.0]:
        er = min(1.0, abs(signed) / absolute) if absolute else 1.0
        c2 = ((0.99 - 0.5) * er + 0.01) ** 2
        v = (1 - c2) * v + c2 * gradient ** 2
        update = -0.5 * math.sqrt(u + 1e-6) / math.sqrt(v + 1e-6) * gradient
        x += update
        u = 0.99 * u + 0.01 * update ** 2
        signed += update
        absolute += abs(update)
        parameter.grad = torch.tensor([gradient], dtype=torch.float64)
        optimizer.step()
        assert math.isclose(parameter.item(), x, rel_tol=1e-12, abs_tol=1e-12)
    before_v = optimizer.state[parameter]["squared_grad"].clone()
    before_u = optimizer.state[parameter]["squared_update"].clone()
    optimizer.reset_epoch()
    assert optimizer.state[parameter]["signed_moves"].item() == 0
    assert optimizer.state[parameter]["absolute_moves"].item() == 0
    assert torch.equal(before_v, optimizer.state[parameter]["squared_grad"])
    assert torch.equal(before_u, optimizer.state[parameter]["squared_update"])
    clone = torch.nn.Parameter(parameter.detach().clone())
    resumed = AdaSmoothDelta([clone])
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    for p, opt in [(parameter, optimizer), (clone, resumed)]:
        p.grad = torch.tensor([-0.2], dtype=torch.float64)
        opt.step()
    assert torch.equal(parameter, clone)
    quadratic = torch.nn.Parameter(torch.tensor([0.0], dtype=torch.float64))
    opt = AdaSmoothDelta([quadratic])
    initial_loss = (quadratic - 3).square().item()
    for _ in range(1000):
        opt.zero_grad()
        loss = (quadratic - 3).square().sum()
        loss.backward()
        opt.step()
    final_loss = (quadratic - 3).square().item()
    assert math.isfinite(final_loss) and final_loss < initial_loss
    report = {"scalar_reference_matches": True, "epoch_reset_preserves_rms": True,
              "state_resume_matches": True, "quadratic_initial_loss": initial_loss,
              "quadratic_final_loss": final_loss}
    output = Path(__file__).resolve().parent / "results" / "optimizer_check.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

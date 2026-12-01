"""AdaSmoothDelta, fixed update-average variant, Jun Lu (2022), section 3.3.

Source: https://arxiv.org/pdf/2204.00825, equations 15, 17, 20, 22.
Implementation conventions explicitly resolving unspecified startup/order:
* ER accumulates actual parameter updates within each epoch; first ER is 1.
* The update uses the PREVIOUS squared-update average (no circular dependency).
* epsilon is inside both RMS roots, allowing startup from zero accumulators.
* The squared-update average includes the actual lr-scaled applied update.
* The fixed decay rho2 of equation 22 is used, not equation 21.
No weight decay, sparse gradients or complex parameters are implemented.
"""

import math

import torch
from torch.optim import Optimizer


class AdaSmoothDelta(Optimizer):
    def __init__(self, params, lr=0.5, rho1=0.5, rho2=0.99, eps=1e-6):
        if not math.isfinite(lr) or lr <= 0:
            raise ValueError("lr must be finite and positive")
        if not 0 <= rho1 < rho2 < 1:
            raise ValueError("Require 0 <= rho1 < rho2 < 1")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive")
        super().__init__(params, dict(lr=lr, rho1=rho1, rho2=rho2, eps=eps))

    @torch.no_grad()
    def reset_epoch(self):
        # Only reset the ER trajectory, not the adaptive RMS accumulators.
        for state in self.state.values():
            state["signed_moves"].zero_()
            state["absolute_moves"].zero_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, rho1, rho2, eps = (group[key] for key in ["lr", "rho1", "rho2", "eps"])
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse or parameter.is_complex():
                    raise RuntimeError("Only dense real parameters supported")
                state = self.state[parameter]
                if not state:
                    for key in ["squared_grad", "squared_update", "signed_moves", "absolute_moves"]:
                        state[key] = torch.zeros_like(parameter)
                absolute = state["absolute_moves"]
                denominator = absolute.clamp_min(torch.finfo(parameter.dtype).tiny)
                er = torch.where(absolute > 0, state["signed_moves"].abs() / denominator, torch.ones_like(absolute)).clamp_(0, 1)
                smoothing_squared = ((rho2 - rho1) * er + (1 - rho2)).square()
                v = state["squared_grad"]
                v.mul_(1 - smoothing_squared).add_(smoothing_squared * gradient.square())
                update = -lr * (state["squared_update"] + eps).sqrt() / (v + eps).sqrt() * gradient
                parameter.add_(update)
                state["squared_update"].mul_(rho2).addcmul_(update, update, value=1 - rho2)
                state["signed_moves"].add_(update)
                state["absolute_moves"].add_(update.abs())
        return loss

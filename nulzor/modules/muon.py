"""Muon optimizer with Polar-Express 5-step Newton-Schulz orthogonalization in fp32."""

from __future__ import annotations

from typing import Iterable, Tuple
import torch
from torch.optim import Optimizer


# Polar-Express / quintic orthogonalization coefficients (5 steps, fp32)
POLAR_EXPRESS_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (8.2051, -22.9019, 16.4607),
    (4.0664, -2.8612, 0.5184),
    (3.9096, -2.8234, 0.5250),
    (3.2856, -2.4153, 0.4853),
    (2.2779, -1.6198, 0.3985),
)


@torch.no_grad()
def polar_express_orthogonalize(grad: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Orthogonalize 2D matrix update strictly in fp32 for T4/fp16 stability."""
    assert grad.ndim == 2
    X = grad.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.t()
        transposed = True

    norm = X.norm()
    if norm <= eps or not torch.isfinite(norm):
        return torch.zeros_like(grad)
    X = X / (norm + eps)

    coeffs = POLAR_EXPRESS_COEFFS[:steps]
    for a, b, c in coeffs:
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.t()
    return X


class Muon(Optimizer):
    """Momentum + Nesterov + Polar-Express 2D orthogonalization + decoupled weight decay."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            nesterov = group["nesterov"]
            wd = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise ValueError(f"Muon expects 2D parameters only, got shape {tuple(p.shape)}")

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)

                buf = state["momentum_buffer"]
                gf = g.float()
                buf.mul_(beta).add_(gf)
                update = gf.add(buf, alpha=beta) if nesterov else buf

                ortho = polar_express_orthogonalize(update, steps=ns_steps)
                # Aspect-ratio scaling per Muon convention: sqrt(max(1, rows / cols))
                scale = max(1.0, p.shape[0] / max(1, p.shape[1])) ** 0.5

                if wd != 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(ortho.to(p.dtype), alpha=-lr * scale)

        return loss

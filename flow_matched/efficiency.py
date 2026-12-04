"""Evaluation-only measured NFE/timing and same-field numerical references."""
import time

import torch

from model import integrate


class FieldCalls:
    """Count executed velocity forwards, not steps or point evaluations."""
    def __init__(self, field):
        self.count = 0
        self.handle = field.register_forward_hook(self._record)

    def _record(self, module, args, output):
        self.count += 1

    def close(self):
        self.handle.remove()


def timed_call(call, device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    result = call()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return result, time.perf_counter() - start


@torch.no_grad()
def integration_reference(deform, xyz, times, steps=512, samples=256):
    """Compare deterministic center samples against RK4 at N and 2N steps.

    This measures numerical error of the same learned field, not GT motion.
    Reference calls and transfers are outside the timed prediction workload.
    """
    if steps < 1 or samples < 1 or len(xyz) == 0 or not times:
        raise ValueError("Positive reference steps, samples and nonempty queries required.")
    # Evenly spaced identities; no GT and no RNG dependence.
    ids = torch.linspace(0, len(xyz) - 1, min(samples, len(xyz)), device=xyz.device).long()
    points = xyz[ids]
    error_sq, convergence_sq = 0.0, 0.0
    for t in times:
        start = deform.solver_config["t0"]
        low = integrate(deform.deform.velocity, points, start, t, steps,
                        method="rk4", exact_steps=True)
        high = integrate(deform.deform.velocity, points, start, t, 2 * steps,
                         method="rk4", exact_steps=True)
        estimate = deform.positions(points, t)
        error_sq += (estimate - high).square().sum(dim=-1).sum().item()
        convergence_sq += (low - high).square().sum(dim=-1).sum().item()
    count = len(points) * len(times)
    return {"integration_rmse": (error_sq / count) ** 0.5,
            "reference_convergence_rmse": (convergence_sq / count) ** 0.5,
            "reference_solver": "rk4", "reference_steps": 2 * steps,
            "reference_samples": len(points), "reference_query_count": len(times)}

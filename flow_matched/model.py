"""Physical-time Neural ODE and frozen-teacher Local Flow Matching."""
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class VelocityField(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(4, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, xyz, time):
        return self.network(torch.cat((xyz, time.expand(len(xyz), 1)), dim=-1))


def integrate(field, xyz, start, end, intervals, checkpoint_steps=False):
    """Explicit midpoint on a fixed physical-time grid, with one partial final step."""
    if not 0 <= start <= end <= 1 or intervals < 1:
        raise ValueError("Timestamps must be ordered within [0, 1] and intervals positive.")

    def step(points, time, delta):
        return points + delta * field(points + delta / 2 * field(points, time), time + delta / 2)

    time = start
    while time < end:
        boundary = (math.floor(time * intervals + 1e-9) + 1) / intervals
        next_time = min(end, boundary)
        args = xyz, xyz.new_tensor(time), xyz.new_tensor(next_time - time)
        xyz = checkpoint(step, *args, use_reentrant=False) if checkpoint_steps else step(*args)
        time = next_time
    return xyz


def local_fm_loss(field, start, end, t_start, t_end, alpha):
    """Match the physical secant velocity at samples on a frozen teacher chord."""
    delta = t_end - t_start
    points = torch.lerp(start.detach(), end.detach(), alpha)
    velocity = (end.detach() - start.detach()) / delta
    return (field(points, t_start + alpha * delta) - velocity).square().sum(dim=-1).mean()


def ode_deformer(upstream, config):
    """Reuse the upstream rotation/scale heads, optimizer schedule and file format."""
    class ODEDeformer(upstream):
        def __init__(self, is_blender=False, is_6dof=False):
            if is_6dof:
                raise ValueError("The physical-time model supports additive position offsets.")
            super().__init__(is_blender, is_6dof)
            self.deform.add_module("velocity", VelocityField(config["width"]).cuda())

        def positions(self, xyz, time):
            return integrate(self.deform.velocity, xyz, config["t0"], time,
                             config["intervals"], torch.is_grad_enabled())

        def step(self, xyz, time_emb):
            time = float(time_emb[0, 0].item())
            def rotation_scale(points, times):
                return self.deform(points, times)[1:]
            if torch.is_grad_enabled():
                rotation, scale = checkpoint(rotation_scale, xyz, time_emb, use_reentrant=False)
            else:
                rotation, scale = rotation_scale(xyz, time_emb)
            return self.positions(xyz, time) - xyz, rotation, scale

    return ODEDeformer

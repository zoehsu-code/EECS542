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
        time = torch.as_tensor(time, device=xyz.device, dtype=xyz.dtype)
        return self.network(torch.cat((xyz, time.expand(len(xyz), 1)), dim=-1))



class D3GVelocityField(nn.Module):
    """Use the original D3G position path as velocity, sharing its backbone.

    These are aliases of the upstream modules, not a second independently sized
    MLP. PyTorch parameters() deduplicates them; optimizer state stays shared.
    Frozen-teacher deepcopy makes independent modules, without a parent cycle.
    """
    def __init__(self, backbone):
        super().__init__()
        if backbone.is_6dof or backbone.D != 8 or backbone.W != 256:
            raise ValueError('D3G-matched velocity requires additive D=8, W=256 backbone')
        self.embed_time_fn = backbone.embed_time_fn
        self.embed_fn = backbone.embed_fn
        self.is_blender = backbone.is_blender
        self.skips = list(backbone.skips)
        if self.is_blender:
            self.timenet = backbone.timenet
        self.linear = backbone.linear
        self.gaussian_warp = backbone.gaussian_warp

    def forward(self, xyz, time):
        time = torch.as_tensor(time, device=xyz.device, dtype=xyz.dtype).expand(len(xyz), 1)
        t_emb = self.embed_time_fn(time)
        if self.is_blender:
            t_emb = self.timenet(t_emb)
        x_emb = self.embed_fn(xyz)
        h = torch.cat([x_emb, t_emb], dim=-1)
        for index, layer in enumerate(self.linear):
            h = torch.relu(layer(h))
            if index in self.skips:
                h = torch.cat([x_emb, t_emb, h], dim=-1)
        return self.gaussian_warp(h)


def velocity_field(backbone, config):
    architecture = config.get('velocity_architecture', 'compact')
    if architecture == 'compact':
        return VelocityField(config['width'])
    if architecture == 'd3g_shared':
        if config['width'] != 256:
            raise ValueError('D3G-matched architecture has fixed width 256')
        return D3GVelocityField(backbone)
    raise ValueError('Unknown velocity architecture: ' + architecture)


def integrate(field, xyz, start, end, intervals, checkpoint_steps=False,
              method="midpoint", exact_steps=False):
    """Differentiable fixed-grid solver; exact_steps allocates steps per query.

    Default retains the training grid (intervals per unit time). Evaluation can
    request exactly N steps from start to end, independent of target time.
    """
    if (not 0 <= start <= end <= 1 or isinstance(intervals, bool)
            or not isinstance(intervals, int) or intervals < 1):
        raise ValueError("Ordered finite timestamps in [0,1] and positive integer steps required.")
    if method not in ("euler", "midpoint", "rk4"):
        raise ValueError("Unknown fixed-step solver.")

    def step(points, time, delta):
        k1 = field(points, time)
        if method == "euler":
            return points + delta * k1
        k2 = field(points + delta / 2 * k1, time + delta / 2)
        if method == "midpoint":
            return points + delta * k2
        k3 = field(points + delta / 2 * k2, time + delta / 2)
        k4 = field(points + delta * k3, time + delta)
        return points + delta / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    if start == end:
        return xyz
    if exact_steps:
        boundaries = [start + (end - start) * j / intervals for j in range(1, intervals)] + [end]
    else:
        boundaries = [j / intervals for j in range(math.floor(start * intervals) + 1,
                      math.ceil(end * intervals)) if start < j / intervals < end] + [end]
    time = start
    for next_time in boundaries:
        args = xyz, xyz.new_tensor(time), xyz.new_tensor(next_time - time)
        xyz = checkpoint(step, *args, use_reentrant=False) if checkpoint_steps else step(*args)
        time = next_time
    return xyz


def local_fm_loss(field, start, end, t_start, t_end, alpha):
    """Match the physical secant velocity at samples on a frozen teacher chord."""
    if not 0 <= t_start < t_end <= 1:
        raise ValueError("Local FM requires distinct ordered timestamps in [0,1].")
    delta = t_end - t_start
    points = torch.lerp(start.detach(), end.detach(), alpha)
    velocity = (end.detach() - start.detach()) / delta
    return (field(points, t_start + alpha * delta) - velocity).square().sum(dim=-1).mean()


def frozen_teacher(field, xyz):
    """Independent stage-one parameters and canonical identities; no GT inputs."""
    from copy import deepcopy
    return deepcopy(field).eval().requires_grad_(False), xyz.detach().clone()


def ode_deformer(upstream, config):
    """Reuse the upstream rotation/scale heads, optimizer schedule and file format."""
    class ODEDeformer(upstream):
        def __init__(self, is_blender=False, is_6dof=False):
            if is_6dof:
                raise ValueError("The physical-time model supports additive position offsets.")
            super().__init__(is_blender, is_6dof)
            self.solver_config = dict(config)
            self.deform.add_module("velocity", velocity_field(self.deform, config).cuda())

        def positions(self, xyz, time):
            settings = self.solver_config
            return integrate(self.deform.velocity, xyz, settings["t0"], time,
                             settings["intervals"], torch.is_grad_enabled(),
                             settings.get("method", "midpoint"), settings.get("exact_steps", False))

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

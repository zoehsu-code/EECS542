"""ReMatching's Gaussian-center rigid prior (Eq. 9), with a finite-difference velocity."""
import torch


def rigid_residual(positions, velocities):
    # The inner least-squares solve may be detached by the envelope theorem.
    # Re-evaluate the residual with differentiable positions and velocities.
    center = positions.detach().mean(dim=0)
    relative = positions - center
    axes = torch.eye(3, device=positions.device, dtype=positions.dtype)
    rotational = torch.cross(
        axes[None].expand(len(positions), -1, -1),
        relative[:, None].expand(-1, 3, -1), dim=-1,
    ).transpose(1, 2)
    translations = axes[None].expand(len(positions), -1, -1)
    design = torch.cat((rotational, translations), dim=-1).reshape(-1, 6)
    with torch.no_grad():
        # CPU lstsq uses the rank-revealing default driver even with degenerate points.
        fitted = torch.linalg.lstsq(
            design.detach().cpu().double(), velocities.detach().reshape(-1, 1).cpu().double()
        ).solution.to(design)
    residual = (design @ fitted).reshape_as(velocities) - velocities
    return residual.square().sum(dim=1).mean()


def center_loss(deform, canonical, fid, limit=2048, eps=0.001):
    # Evenly spaced deterministic subsampling does not alter the training RNG.
    step = max(1, (len(canonical) + limit - 1) // limit)
    centers = canonical[::step]
    t = fid.reshape(1, 1)
    lo, hi = (t - eps).clamp(min=0), (t + eps).clamp(max=1)
    xyz = centers.detach()
    displacement, _, _ = deform.step(xyz, t.expand(len(xyz), -1))
    low, _, _ = deform.step(xyz, lo.expand(len(xyz), -1))
    high, _, _ = deform.step(xyz, hi.expand(len(xyz), -1))
    return rigid_residual(centers + displacement, (high - low) / (hi - lo))

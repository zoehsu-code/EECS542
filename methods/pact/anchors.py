"""Frozen reference-frame Gaussian bindings and a robust 2D track loss."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def project(positions, camera):
    homogeneous = torch.cat((positions, torch.ones_like(positions[:, :1])), dim=1)
    clip = homogeneous @ camera.full_proj_transform
    depth = (homogeneous @ camera.world_view_transform)[:, 2]
    size = positions.new_tensor([camera.image_width, camera.image_height])
    # Dataset xy uses corner-origin pixel coordinates (pixel i has center i + 0.5).
    return (clip[:, :2] / clip[:, 3:4].clamp_min(1e-6) + 1) * size / 2, depth


class PACT:
    def __init__(self, dataset):
        rows = json.loads((Path(dataset) / "landmarks.json").read_text())
        self.targets = {}
        for row in rows:
            if row["split"] == "train":
                points = {p["id"]: p["xy"] for p in row["points"] if p["pact_train"] and p["visible"]}
                if points:
                    self.targets[Path(row["file_path"]).stem] = points
        if not self.targets:
            raise ValueError("No visible PACT training annotations.")
        self.bindings = {}

    @torch.no_grad()
    def bind(self, camera, centers, opacity, radii):
        xy, depth = project(centers, camera)
        for name, point in self.targets[camera.image_name].items():
            distance = (xy - xy.new_tensor(point)).norm(dim=1)
            candidates = torch.where((depth > 0) & (radii > 0) & (distance <= radii))[0]
            if not len(candidates):
                raise RuntimeError(f"No projected Gaussian footprint covers the reference {name} landmark.")
            ids = candidates[depth[candidates].argsort()]
            sigma = (radii[ids].float() / 3).clamp_min(0.5)
            alpha = (opacity.flatten()[ids] * torch.exp(-0.5 * (distance[ids] / sigma).square())).clamp(0, 0.99)
            transmission = torch.cat((alpha.new_ones(1), (1 - alpha).cumprod(dim=0)[:-1]))
            values, indices = (alpha * transmission).topk(min(8, len(ids)))
            if values.sum().item() <= 1e-8:
                raise RuntimeError(f"Insufficient opacity for reference {name} binding.")
            self.bindings[name] = (ids[indices], values / values.sum())
            estimate, _ = project((centers[ids[indices]] * self.bindings[name][1][:, None]).sum(dim=0, keepdim=True), camera)
            print(f"PACT reference {camera.image_name}, {name}: "
                  f"{(estimate[0] - xy.new_tensor(point)).norm().item():.2f} px")

    def loss(self, camera, centers):
        terms = []
        for name, point in self.targets.get(camera.image_name, {}).items():
            ids, weights = self.bindings[name]
            center = (centers[ids] * weights[:, None]).sum(dim=0, keepdim=True)
            prediction, _ = project(center, camera)
            terms.append(F.huber_loss(prediction[0], centers.new_tensor(point), delta=2.0))
        return torch.stack(terms).mean() if terms else centers.new_zeros(())

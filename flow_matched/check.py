"""CPU sanity checks for the proposal's solver, loss and trajectory metrics."""
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from common import dump
from evaluate import evaluate_tracks
from model import VelocityField, integrate, local_fm_loss
from predict import sample_pixels


def main():
    x0 = torch.zeros(3, 3)
    c = torch.tensor([1.0, 2.0, -3.0])
    constant = lambda x, t: c.expand_as(x)
    actual = integrate(constant, x0, 0, 0.53, 8)
    torch.testing.assert_close(actual, 0.53 * c.expand_as(x0))

    field = VelocityField(8)
    end = torch.tensor([[2.0, 0.0, 0.0]]).expand_as(x0).clone().requires_grad_(True)
    alpha = torch.full((3, 1), 0.25)
    oracle = lambda x, t: x.new_tensor([4., 0., 0.]).expand_as(x)
    torch.testing.assert_close(local_fm_loss(oracle, x0, end, 0.0, 0.5, alpha), torch.tensor(0.0))
    loss = local_fm_loss(field, x0, end, 0.0, 0.5, alpha)
    loss.backward()
    assert end.grad is None and field.network[-1].bias.grad.norm() > 0
    field.zero_grad()
    integrate(field, x0, 0, 0.5, 4, checkpoint_steps=True).sum().backward()
    assert field.network[-1].bias.grad.norm() > 0
    image = torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)
    torch.testing.assert_close(sample_pixels(image, torch.tensor([[1.0, 0.0]]))[0], image[:, 0, 1])

    with TemporaryDirectory() as folder:
        data = Path(folder)
        point = {"id": "red", "xyz": [0, 0, 0], "visible": True}
        dump(data / "landmarks.json", [
            {"file_path": "train/r_0.png", "split": "train", "time": 0.0, "points": [point]},
            {"file_path": "test/r_1.png", "split": "test", "time": 0.5, "points": [point]},
        ])
        pred = {"reference": "r_0", "reference_xyz": [[0, 0, 0]], "ids": ["red"],
                "tracks": [{"name": "r_1", "time": 0.5, "xyz": [[0, 0, 0]]}]}
        result, _ = evaluate_tracks(data, pred, "test", [{"name": "r_1"}])
        assert result["3d_epe"] == 0
        pred["tracks"][0]["xyz"][0][0] = 1
        result, _ = evaluate_tracks(data, pred, "test", [{"name": "r_1"}])
        assert result["3d_epe"] == 1
    print("CPU checks passed: solver, Local FM target and gradients, pixel sampling, 3D EPE.")


if __name__ == "__main__":
    main()

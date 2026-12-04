"""Execute upstream CUDA extensions on the allocated GPU before training."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout))
    import numpy as np
    import torch
    import torchvision
    import lpips
    from simple_knn._C import distCUDA2
    from gaussian_renderer import render
    from scene import GaussianModel
    from scene.cameras import Camera
    from utils.graphics_utils import BasicPointCloud

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable in allocated GPU job')
    print('GPU:', torch.cuda.get_device_name(0), 'capability:', torch.cuda.get_device_capability(0),
          'PyTorch:', torch.__version__, 'built CUDA:', torch.version.cuda, flush=True)
    rng = np.random.RandomState(542)
    xyz = rng.uniform(-0.2, 0.2, (32, 3)).astype(np.float32)
    xyz[:, 2] += 2
    distance = distCUDA2(torch.tensor(xyz, device='cuda').contiguous())
    torch.cuda.synchronize()
    if not torch.isfinite(distance).all().item():
        raise RuntimeError('simple-knn returned nonfinite distances')
    print('simple-knn kernel execution passed', flush=True)

    cloud = GaussianModel(0)
    cloud.create_from_pcd(BasicPointCloud(points=xyz, colors=np.full_like(xyz, 0.5),
                                        normals=np.zeros_like(xyz)), 1.)
    camera = Camera(colmap_id=0, R=np.eye(3), T=np.zeros(3), FoVx=1., FoVy=1.,
                    image=torch.zeros(3, 32, 32), gt_alpha_mask=None,
                    image_name='cuda_preflight', uid=0, fid=0.)
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    image = render(camera, cloud, pipe, torch.zeros(3, device='cuda'), 0., 0., 0.)['render']
    if not torch.isfinite(image).all().item() or image.abs().sum().item() == 0:
        raise RuntimeError('Preflight rasterizer produced invalid or empty RGB')
    image.sum().backward()
    torch.cuda.synchronize()
    if cloud.get_xyz.grad is None or not torch.isfinite(cloud.get_xyz.grad).all().item():
        raise RuntimeError('Preflight rasterizer center gradients are invalid')
    print('Rasterizer forward/backward kernel execution passed', flush=True)
    lpips.LPIPS(net='vgg').cuda().eval()
    print('CUDA extension and LPIPS preflight passed:', args.checkout, flush=True)


if __name__ == '__main__':
    main()

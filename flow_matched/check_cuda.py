"""Execute upstream CUDA extensions on the allocated GPU before training."""
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace

from train import controlled_source, replace_once


def require_rasterizer_interface(module):
    import inspect
    parameters = inspect.signature(module.GaussianRasterizer.forward).parameters
    if 'means2D_densify' not in parameters:
        raise RuntimeError(
            'Installed rasterizer does not accept means2D_densify: ' +
            str(getattr(module, '__file__', 'unknown path')) +
            '. Run bash great_lakes/build_rasterizers.sh to build the pinned isolated overlays.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout))
    import numpy as np
    import torch
    import torchvision
    import lpips
    import diff_gaussian_rasterization
    print('Rasterizer package:', diff_gaussian_rasterization.__file__, flush=True)
    require_rasterizer_interface(diff_gaussian_rasterization)
    from simple_knn._C import distCUDA2
    from gaussian_renderer import render
    from scene import GaussianModel, DeformModel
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
    # Verify actual attributes, including negative coordinates, not learned RGB.
    from predict import attributes
    with torch.no_grad():
        background = torch.zeros(3, device='cuda')
        alpha = attributes(camera, cloud, pipe, background, (0., 0., 0.), torch.ones_like(cloud.get_xyz))
        value = cloud.get_xyz.new_tensor([-1., .25, 2.])
        image = attributes(camera, cloud, pipe, background, (0., 0., 0.), value.expand_as(cloud.get_xyz))
        torch.testing.assert_close(image, alpha * value[:, None, None], atol=2e-5, rtol=2e-4)
    print('Explicit signed-attribute rasterization passed', flush=True)
    # Validate the guarded source adapter and M2's extra dependencies/config.
    source = (args.checkout / 'train.py').read_text()
    config_file = args.checkout / 'rematching/arguments.conf'
    if config_file.is_file():
        from pyhocon import ConfigFactory
        from rematching.mvf_utils import general
        from rematching.mvf_utils.renaming import full_name
        conf = ConfigFactory.parse_file(str(config_file))
        prior = full_name(conf.get_string('prior.name'))
        if prior is None:
            raise ValueError('Unsupported official ReMatching prior')
        general.get_class(prior)
        replace_once(source, '"./rematching/arguments.conf"', repr(str(config_file)))
        print('ReMatching config and selected prior import passed:', prior, flush=True)
    else:
        compile(controlled_source(source), str(args.checkout / 'train.py'), 'exec')
        from model import ode_deformer
        ode = ode_deformer(DeformModel, {"width": 8, "t0": 0., "intervals": 2})(is_blender=True)
        offsets = ode.step(cloud.get_xyz.detach(), cloud.get_xyz.new_full((len(xyz), 1), .25))
        (offsets[0].sum() + offsets[1].square().mean() + offsets[2].square().mean()).backward()
        gradient = ode.deform.velocity.network[-1].bias.grad
        if gradient is None or not torch.isfinite(gradient).all().item() or gradient.abs().sum().item() == 0:
            raise RuntimeError('ODE velocity gradients failed through the upstream deformation adapter')
        torch.cuda.synchronize()
        print('Pinned ODE adapter source and CUDA backward checks passed', flush=True)
    import PIL.Image
    if not hasattr(PIL.Image, 'Resampling'):
        raise RuntimeError('Dataset generator requires Pillow 9.1+ (Image.Resampling)')
    lpips.LPIPS(net='vgg').cuda().eval()
    print('CUDA extension and LPIPS preflight passed:', args.checkout, flush=True)


if __name__ == '__main__':
    main()

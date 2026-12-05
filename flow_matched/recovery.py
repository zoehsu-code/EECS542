"""Atomic, versioned recovery of controlled ODE training (trusted local files)."""
import os
from pathlib import Path
import random
import numpy as np
import torch

PARAMETERS = ('_xyz', '_features_dc', '_features_rest', '_opacity', '_scaling', '_rotation')
BUFFERS = ('max_radii2D', 'xyz_gradient_accum', 'denom')


def load_state(path):
    # PyTorch 2.6 changed the default; snapshots include Python/NumPy RNG state.
    return torch.load(path, map_location='cpu', weights_only=False)


def atomic_json(path, value):
    import json
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def latest(run):
    folder = Path(run) / 'recovery'
    candidates = sorted(folder.glob('step_*.pth'), reverse=True)
    if not candidates:
        return None
    errors = []
    for path in candidates:
        try:
            state = load_state(path)
            if state['version'] != 1 or state['iteration'] != int(path.stem.split('_')[1]):
                raise ValueError('Invalid recovery header')
            return state
        except Exception as error:
            errors.append(str(path) + ': ' + str(error))
    raise RuntimeError('No readable recovery snapshot: ' + '; '.join(errors))


def save(experiment, cloud, deform, iteration, cameras):
    folder = experiment.args.output / 'recovery'
    folder.mkdir(exist_ok=True)
    state = {
        'version': 1, 'iteration': iteration,
        'identity': experiment.identity,
        'parameters': {k: getattr(cloud, k).detach() for k in PARAMETERS},
        'buffers': {k: getattr(cloud, k).detach() for k in BUFFERS},
        'sh_degree': cloud.active_sh_degree, 'spatial_lr_scale': cloud.spatial_lr_scale,
        'cloud_optimizer': cloud.optimizer.state_dict(), 'deform': deform.deform.state_dict(),
        'deform_optimizer': deform.optimizer.state_dict(),
        'python_rng': random.getstate(), 'numpy_rng': np.random.get_state(),
        'torch_rng': torch.get_rng_state(),
        'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        'fm_rng': experiment.generator.get_state(),
        'viewpoint_stack': [cam.image_name for cam in cameras] if cameras is not None else None,
        'last_fm': getattr(experiment, 'last_fm', None),
        'training_seconds': experiment.elapsed(),
        'teacher': experiment.teacher.state_dict() if experiment.teacher is not None else None,
        'teacher_xyz': experiment.teacher_xyz if experiment.teacher is not None else None,
    }
    path = folder / f'step_{iteration:09d}.pth'
    temp = path.with_suffix('.pth.tmp')
    with temp.open('wb') as stream:
        torch.save(state, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    # Retain two complete snapshots; interrupted .tmp files are never selected.
    for old in sorted(folder.glob('step_*.pth'), reverse=True)[2:]:
        old.unlink()
    print(f'[ITER {iteration}] Recovery checkpoint: {path}', flush=True)


def restore(experiment, cloud, deform, opt, scene):
    state = experiment.resume_state
    device = cloud.get_xyz.device
    for key in PARAMETERS:
        setattr(cloud, key, torch.nn.Parameter(state['parameters'][key].to(device).requires_grad_(True)))
    cloud.training_setup(opt)
    cloud.spatial_lr_scale = state['spatial_lr_scale']
    for key in BUFFERS:
        setattr(cloud, key, state['buffers'][key].to(device))
    cloud.active_sh_degree = state['sh_degree']
    cloud.optimizer.load_state_dict(state['cloud_optimizer'])
    deform.deform.load_state_dict(state['deform'])
    deform.optimizer.load_state_dict(state['deform_optimizer'])
    if state['teacher'] is not None:
        from model import frozen_teacher
        experiment.teacher, experiment.teacher_xyz = frozen_teacher(deform.deform.velocity, state['teacher_xyz'].to(device))
        experiment.teacher.load_state_dict(state['teacher'])
    elif experiment.args.method == 'm4':
        raise ValueError('M4 recovery snapshot is missing its original frozen teacher')
    experiment.last_fm = state['last_fm']
    # Do not retain duplicate FM rows from updates lost after the checkpoint.
    log = experiment.args.output / 'fm_loss.jsonl'
    if log.is_file():
        import json
        original = log.read_text()
        retained = []
        for line in original.splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row['iteration'] <= state['iteration']:
                retained.append(line)
        if '\n'.join(retained) + ('\n' if retained else '') != original:
            import time
            log.rename(log.with_name('fm_loss.before-resume-' + str(time.time_ns()) + '.jsonl'))
            log.write_text('\n'.join(retained) + ('\n' if retained else ''))
    lookup = {cam.image_name: cam for cam in scene.getTrainCameras()}
    names = state['viewpoint_stack']
    experiment.restored_cameras = [lookup[name] for name in names] if names is not None else None
    random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    if state['cuda_rng']:
        torch.cuda.set_rng_state_all(state['cuda_rng'])
    experiment.generator.set_state(state['fm_rng'])

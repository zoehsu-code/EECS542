"""Position-only ODE adapter; the original D3G network and renderer are reused."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def integrate(field, initial, end, intervals=8, checkpoint_steps=False):
    """Midpoint integration on a shared grid over normalized physical time."""
    if not 0 <= end <= 1 or intervals < 1:
        raise ValueError('Expected normalized time in [0,1] and positive intervals')
    if end == 0:
        return initial
    boundaries = [i / intervals for i in range(1, math.ceil(end * intervals)) if i / intervals < end] + [end]
    state, time = initial, 0.
    def step(points, t, dt):
        k1 = field(points, t)
        return points + dt * field(points + dt*k1/2, t + dt/2)
    for target in boundaries:
        arguments = state, state.new_tensor(time), state.new_tensor(target-time)
        state = checkpoint(step, *arguments, use_reentrant=False) if checkpoint_steps else step(*arguments)
        time = target
    return state


def features(network, xyz, time):
    """The exact upstream shared backbone; no copied or independently sized MLP."""
    t_emb = network.embed_time_fn(time)
    if network.is_blender:
        t_emb = network.timenet(t_emb)
    x_emb = network.embed_fn(xyz)
    h = torch.cat((x_emb, t_emb), -1)
    for index, layer in enumerate(network.linear):
        h = torch.relu(layer(h))
        if index in network.skips:
            h = torch.cat((x_emb, t_emb, h), -1)
    return h


def initial_positions(network, xyz, condition):
    if condition == 'canonical':
        return xyz
    return xyz + network.initial_offset(features(network, xyz, xyz.new_zeros((len(xyz),1))))


def velocity(network, xyz, time):
    t = torch.as_tensor(time, device=xyz.device, dtype=xyz.dtype).expand(len(xyz),1)
    return network(xyz,t)[0]


class PositionMotion:
    def __init__(self, network, is_6dof=False):
        self.network = network
        self.is_6dof = is_6dof
        self.explicit_mode = os.environ.get('D3G_POSITION_MODE')
        self.teacher = None
        self.generator = None
        self.configure({'mode': self.explicit_mode or 'direct',
            'intervals': int(os.environ.get('D3G_ODE_INTERVALS','8')),
            'initial_condition': os.environ.get('D3G_INITIAL_CONDITION','learned'),
            'fm_teacher': os.environ.get('D3G_FM_TEACHER'),
            'fm_teacher_iteration': int(os.environ.get('D3G_FM_TEACHER_ITERATION','30000')),
            'fm_start': int(os.environ.get('D3G_FM_START','30000')),
            'fm_weight': float(os.environ.get('D3G_FM_WEIGHT','0.01')),
            'fm_samples': int(os.environ.get('D3G_FM_SAMPLES','2048'))})

    def configure(self, config):
        if config['mode'] not in ('direct','ode','ode_fm'):
            raise ValueError('Expected direct, ode or ode_fm position mode')
        if config['initial_condition'] not in ('canonical','learned'):
            raise ValueError('Expected canonical or learned initial condition')
        if min(config['intervals'],config['fm_samples']) < 1 or config['fm_weight'] <= 0:
            raise ValueError('Positive integration/sample budgets and FM weight required')
        if config['mode'] != 'direct' and self.is_6dof:
            raise ValueError('Position-only ODE supports the additive D3G mode, not SE(3)')
        if config['mode'] != 'direct' and config['initial_condition'] == 'learned':
            if not hasattr(self.network,'initial_offset'):
                reference = next(self.network.parameters())
                head = nn.Linear(self.network.W,3).to(reference.device)
                nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
                self.network.add_module('initial_offset',head)
        elif hasattr(self.network,'initial_offset'):
            raise ValueError('Refuse to silently discard a learned initial-position head')
        self.config = dict(config)

    def positions(self, xyz, time):
        initial = initial_positions(self.network,xyz,self.config['initial_condition'])
        return integrate(lambda points,t: velocity(self.network,points,t), initial, time,
                         self.config['intervals'], torch.is_grad_enabled())

    def step(self, xyz, time_emb):
        original = self.network(xyz,time_emb)
        if self.config['mode'] == 'direct':
            return original
        time = float(time_emb[0,0])
        if not torch.allclose(time_emb,time_emb.new_full(time_emb.shape,time)):
            raise ValueError('One render query must use one physical timestamp')
        return self.positions(xyz,time)-xyz, original[1], original[2]

    def save(self, folder):
        target = Path(folder)/'position_mode.json'
        target.write_text(json.dumps(self.config,indent=2)+'\n')

    def load(self, folder):
        metadata = Path(folder)/'position_mode.json'
        if metadata.is_file():
            config = json.loads(metadata.read_text())
        else:
            config = {**self.config,'mode':'direct','initial_condition':'canonical'}
        if self.explicit_mode is not None and self.explicit_mode != config['mode']:
            raise ValueError('Requested mode differs from the mode used to train this checkpoint')
        self.configure(config)

    def load_teacher(self):
        config = self.config
        if not config['fm_teacher']:
            raise ValueError('ODE+FM requires D3G_FM_TEACHER pointing to a completed ODE run')
        root = Path(config['fm_teacher']); iteration = config['fm_teacher_iteration']
        folder = root/'deform'/('iteration_'+str(iteration))
        teacher_config = json.loads((folder/'position_mode.json').read_text())
        if teacher_config['mode'] != 'ode' or teacher_config['initial_condition'] != config['initial_condition']:
            raise ValueError('FM teacher must be an ODE model with matching initial condition')
        self.teacher_config = teacher_config
        self.teacher = deepcopy(self.network).eval().requires_grad_(False)
        self.teacher.load_state_dict(torch.load(folder/'deform.pth',map_location='cpu'))
        from plyfile import PlyData
        import numpy as np
        ply = PlyData.read(str(root/'point_cloud'/('iteration_'+str(iteration))/'point_cloud.ply'))
        xyz = np.stack([np.asarray(ply['vertex'][key]) for key in ('x','y','z')],axis=1)
        self.teacher_xyz = next(self.network.parameters()).new_tensor(xyz)
        self.generator = torch.Generator(device=self.teacher_xyz.device).manual_seed(313)

    def regularization(self, scene, iteration, warmup):
        if self.config['mode'] != 'ode_fm' or iteration < max(warmup,self.config['fm_start']):
            return 0.
        if self.teacher is None:
            self.load_teacher()
        times = sorted({float(cam.fid) for cam in scene.getTrainCameras()})
        if len(times)<2:
            raise ValueError('Local FM requires at least two distinct training times')
        device = self.teacher_xyz.device
        k = int(torch.randint(len(times)-1,(),device=device,generator=self.generator))
        a,b = times[k:k+2]
        ids = torch.randint(len(self.teacher_xyz),(self.config['fm_samples'],),device=device,generator=self.generator)
        with torch.no_grad():
            initial = initial_positions(self.teacher,self.teacher_xyz[ids],self.teacher_config['initial_condition'])
            field = lambda points,t: velocity(self.teacher,points,t)
            xa = integrate(field,initial,a,self.teacher_config['intervals'])
            xb = integrate(field,initial,b,self.teacher_config['intervals'])
            fraction = torch.rand((len(ids),1),device=device,generator=self.generator)
            points = torch.lerp(xa,xb,fraction)
            target = (xb-xa)/(b-a)
        loss = (velocity(self.network,points,a+(b-a)*fraction)-target).square().sum(-1).mean()
        if iteration % 100 == 0:
            print('[ITER {}] Local FM raw={} weighted={}'.format(iteration,float(loss.detach()),float(loss.detach())*self.config['fm_weight']),flush=True)
        return self.config['fm_weight']*loss

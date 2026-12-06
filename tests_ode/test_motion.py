import importlib.util
from pathlib import Path
import os
import sys
import tempfile
import unittest
from unittest import mock
from copy import deepcopy
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Load just the new module, avoiding scene/__init__.py and CUDA extensions.
spec=importlib.util.spec_from_file_location('position_ode',ROOT/'scene/ode_motion.py')
motion=importlib.util.module_from_spec(spec);spec.loader.exec_module(motion)
from utils.time_utils import DeformNetwork


class MotionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.threads=torch.get_num_threads();torch.set_num_threads(1)
 @classmethod
 def tearDownClass(cls):torch.set_num_threads(cls.threads)
 def adapter(self,mode='ode',condition='learned'):
  network=DeformNetwork(is_blender=True)
  with mock.patch.dict(os.environ,{'D3G_POSITION_MODE':mode,'D3G_INITIAL_CONDITION':condition,'D3G_ODE_INTERVALS':'2'}):
   adapter=motion.PositionMotion(network)
  return network,adapter
 def test_direct_mode_is_exact_and_does_not_change_parameters_or_rng(self):
  network=DeformNetwork(is_blender=True);xyz=torch.randn(4,3);times=torch.full((4,1),.5)
  expected=network(xyz,times);rng=torch.get_rng_state().clone();before=list(network.parameters())
  with mock.patch.dict(os.environ,{'D3G_POSITION_MODE':'direct'}):adapter=motion.PositionMotion(network)
  self.assertTrue(torch.equal(rng,torch.get_rng_state()))
  self.assertEqual([id(p) for p in before],[id(p) for p in network.parameters()])
  for a,b in zip(adapter.step(xyz,times),expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
  self.assertEqual(adapter.regularization(None,40000,3000),0.)
 def test_initial_offset_is_trainable_and_rotation_scale_are_unchanged(self):
  network,adapter=self.adapter();xyz=torch.randn(4,3)
  self.assertEqual(sum(p.numel() for p in network.parameters()),523051)
  with torch.no_grad():
   network.gaussian_warp.weight.zero_();network.gaussian_warp.bias.fill_(.2)
   network.initial_offset.bias.fill_(.1)
  first=adapter.step(xyz,torch.zeros(4,1))[0]
  torch.testing.assert_close(first,torch.full_like(xyz,.1))
  first.sum().backward()
  torch.testing.assert_close(network.initial_offset.bias.grad,torch.full((3,),4.))
  times=torch.full((4,1),.5);original=network(xyz,times);actual=adapter.step(xyz,times)
  torch.testing.assert_close(actual[0],torch.full_like(xyz,.2))
  torch.testing.assert_close(actual[1],original[1],rtol=0,atol=0)
  torch.testing.assert_close(actual[2],original[2],rtol=0,atol=0)
 def test_midpoint_and_backprop_match_analytic_linear_dynamics(self):
  rate=torch.nn.Parameter(torch.tensor(.2));xyz=torch.ones(3,3)
  result=motion.integrate(lambda x,t:rate*x,xyz,1.,32,True)
  torch.testing.assert_close(result,torch.full_like(xyz,torch.exp(rate).item()),atol=1e-5,rtol=1e-5)
  result.sum().backward();self.assertGreater(float(rate.grad),0)
 def test_checkpoint_sidecar_recreates_head_and_keeps_teacher_lazy(self):
  network,adapter=self.adapter('ode_fm')
  with tempfile.TemporaryDirectory() as directory:
   path=Path(directory);adapter.save(path);torch.save(network.state_dict(),path/'weights.pth')
   with mock.patch.dict(os.environ,{},clear=True):fresh=motion.PositionMotion(DeformNetwork(is_blender=True))
   fresh.load(path);fresh.network.load_state_dict(torch.load(path/'weights.pth',weights_only=False))
   self.assertIsNone(fresh.teacher)
   self.assertEqual(fresh.config['mode'],'ode_fm')
   xyz=torch.randn(3,3);t=torch.full((3,1),.4)
   for a,b in zip(adapter.step(xyz,t),fresh.step(xyz,t)):torch.testing.assert_close(a,b,rtol=0,atol=0)
 def test_fm_uses_frozen_teacher_and_teacher_initial_state(self):
  network,adapter=self.adapter('ode_fm');adapter.config.update(fm_start=30000,fm_samples=8)
  adapter.teacher=deepcopy(network).eval().requires_grad_(False)
  with torch.no_grad():adapter.teacher.initial_offset.bias.fill_(.25)
  adapter.teacher_xyz=torch.randn(8,3)
  adapter.teacher_config=dict(adapter.config)
  adapter.generator=torch.Generator().manual_seed(313)
  saved=deepcopy(adapter.teacher.state_dict())
  scene=type('Scene',(),{'getTrainCameras':lambda self:[type('Cam',(),{'fid':torch.tensor(t)})() for t in [0.,.5,1.]]})()
  self.assertEqual(adapter.regularization(scene,29999,3000),0.)
  loss=adapter.regularization(scene,30001,3000);self.assertTrue(torch.isfinite(loss));loss.backward()
  self.assertIsNotNone(network.gaussian_warp.weight.grad)
  for key,value in saved.items():torch.testing.assert_close(adapter.teacher.state_dict()[key],value,rtol=0,atol=0)
  self.assertTrue(all(p.grad is None and not p.requires_grad for p in adapter.teacher.parameters()))
 def test_canonical_mode_adds_no_head(self):
  network,adapter=self.adapter(condition='canonical');xyz=torch.randn(3,3)
  self.assertFalse(hasattr(network,'initial_offset'))
  torch.testing.assert_close(adapter.positions(xyz,0),xyz,rtol=0,atol=0)
 def test_real_teacher_export_loads_ply_and_frozen_initial_map(self):
  try:import plyfile
  except ImportError:self.skipTest('requires baseline plyfile dependency')
  with tempfile.TemporaryDirectory() as directory:
   root=Path(directory);folder=root/'deform/iteration_30000';folder.mkdir(parents=True)
   teacher,teacher_motion=self.adapter('ode')
   with torch.no_grad():teacher.initial_offset.bias.fill_(.3)
   teacher_motion.save(folder);torch.save(teacher.state_dict(),folder/'deform.pth')
   points=root/'point_cloud/iteration_30000';points.mkdir(parents=True)
   (points/'point_cloud.ply').write_text('ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\nproperty float z\nend_header\n0 0 0\n1 2 3\n')
   student,adapter=self.adapter('ode_fm');adapter.config['fm_teacher']=str(root)
   rng=torch.get_rng_state().clone();adapter.load_teacher()
   self.assertTrue(torch.equal(rng,torch.get_rng_state()))
   expected=adapter.teacher_xyz+.3
   actual=motion.initial_positions(adapter.teacher,adapter.teacher_xyz,'learned')
   torch.testing.assert_close(actual,expected)
   self.assertIsNot(adapter.teacher.initial_offset,student.initial_offset)
   self.assertTrue(all(not p.requires_grad for p in adapter.teacher.parameters()))

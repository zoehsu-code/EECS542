"""Validate the actual pinned D3G backbone, not a lookalike replacement MLP."""
from copy import deepcopy
import io
import os
from pathlib import Path
import sys
import unittest
from unittest import mock
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'flow_matched'))
from model import D3GVelocityField, frozen_teacher, ode_deformer, velocity_field, VelocityField


@unittest.skipUnless(os.environ.get('D3G_CHECKOUT'), 'needs pinned D3G source')
class D3GVelocityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.environ['D3G_CHECKOUT'])
        from utils.time_utils import DeformNetwork
        cls.backbone_class = DeformNetwork
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_original_position_output_and_parameters_are_shared_exactly(self):
        torch.manual_seed(71)
        backbone = self.backbone_class(is_blender=True)
        count = sum(p.numel() for p in backbone.parameters())
        xyz = torch.randn(5,3)
        times = torch.linspace(0,1,5)[:,None]
        expected = backbone(xyz,times)[0]
        field = D3GVelocityField(backbone)
        backbone.add_module('velocity',field)
        torch.testing.assert_close(field(xyz,times), expected, rtol=0, atol=0)
        self.assertIs(field.linear,backbone.linear)
        self.assertIs(field.timenet,backbone.timenet)
        self.assertIs(field.gaussian_warp,backbone.gaussian_warp)
        self.assertEqual(count,522280)
        self.assertEqual(sum(p.numel() for p in backbone.parameters()),count)
        params=list(backbone.parameters())
        self.assertEqual(len(params),len({id(p) for p in params}))
        self.assertEqual(len(field.linear),8)
        self.assertEqual(field.linear[0].out_features,256)

    def test_backward_teacher_independence_and_checkpoint_roundtrip(self):
        network_class=self.backbone_class
        class Upstream:
            def __init__(self,is_blender=False,is_6dof=False):
                self.deform=network_class(is_blender=is_blender,is_6dof=is_6dof)
        config={'width':256,'intervals':2,'t0':0.,'velocity_architecture':'d3g_shared'}
        with mock.patch.object(torch.nn.Module,'cuda',lambda self: self):
            adapted=ode_deformer(Upstream,config)(is_blender=True)
            xyz=torch.randn(4,3)
            teacher,canonical=frozen_teacher(adapted.deform.velocity,xyz)
            original=deepcopy(teacher.state_dict())
            optimizer=torch.optim.Adam(adapted.deform.parameters(),lr=1e-3)
            offsets=adapted.step(xyz,torch.full((4,1),.25))
            (offsets[0].square().sum()+offsets[1].square().sum()+offsets[2].square().sum()).backward()
            self.assertIsNotNone(adapted.deform.gaussian_warp.weight.grad)
            self.assertTrue(torch.isfinite(adapted.deform.gaussian_warp.weight.grad).all())
            optimizer.step()
            for key,value in original.items():
                torch.testing.assert_close(teacher.state_dict()[key],value,rtol=0,atol=0)
            self.assertFalse(teacher.training)
            self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
            torch.testing.assert_close(canonical,xyz)
            stream=io.BytesIO(); torch.save(adapted.deform.state_dict(),stream);stream.seek(0)
            restored=ode_deformer(Upstream,config)(is_blender=True)
            restored.deform.load_state_dict(torch.load(stream,weights_only=False))
            torch.testing.assert_close(restored.positions(xyz,.25),adapted.positions(xyz,.25),rtol=0,atol=0)
            self.assertIs(restored.deform.linear,restored.deform.velocity.linear)

    def test_old_compact_configuration_stays_loadable(self):
        backbone=self.backbone_class(is_blender=True)
        field=velocity_field(backbone,{'width':64,'intervals':8,'t0':0.})
        self.assertIsInstance(field,VelocityField)
        self.assertEqual(sum(p.numel() for p in field.parameters()),8835)
        with self.assertRaises(ValueError):
            velocity_field(backbone,{'width':64,'velocity_architecture':'d3g_shared'})

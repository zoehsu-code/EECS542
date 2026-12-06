import ast
from pathlib import Path
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[1]
PIN='ac423728df780ee57a82025a6d7c4c7312fdf9bb'

def original(name):return subprocess.check_output(['git','-C',str(ROOT),'show',PIN+':'+name])

class ScopeTests(unittest.TestCase):
 def test_network_renderer_gaussians_and_defaults_are_original(self):
  for name in ['utils/time_utils.py','arguments/__init__.py','scene/gaussian_model.py',
               'gaussian_renderer/__init__.py','scene/__init__.py','scene/dataset_readers.py',
               'render.py','metrics.py','utils/general_utils.py']:
   self.assertEqual((ROOT/name).read_bytes(),original(name),name)
 def test_training_loop_only_adds_one_fm_loss_line(self):
  added=b'        loss = loss + deform.regularization(scene, iteration, opt.warm_up)\n'
  current=(ROOT/'train.py').read_bytes();self.assertEqual(current.count(added),1)
  self.assertEqual(current.replace(added,b''),original('train.py'))
 def test_optimizer_and_scheduler_methods_unchanged(self):
  def methods(source):
   tree=ast.parse(source)
   cls=next(node for node in tree.body if isinstance(node,ast.ClassDef))
   return {node.name:ast.dump(node,include_attributes=False) for node in cls.body if isinstance(node,ast.FunctionDef)}
  a,b=methods(original('scene/deform_model.py')),methods((ROOT/'scene/deform_model.py').read_text())
  for name in ['train_setting','update_learning_rate']:self.assertEqual(a[name],b[name])

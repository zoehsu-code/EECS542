"""Fixed-camera time sweep using native D3G scene/model/renderer loaders."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import imageio
import numpy as np
import torch
from arguments import ModelParams,PipelineParams,get_combined_args
from scene import Scene,DeformModel,GaussianModel
from gaussian_renderer import render
from utils.general_utils import safe_state

parser=argparse.ArgumentParser()
mp=ModelParams(parser,sentinel=True);pp=PipelineParams(parser)
parser.add_argument('--model',dest='model_path',required=True)
parser.add_argument('--iteration',type=int,default=40000)
args=get_combined_args(parser)
safe_state(False)
with torch.no_grad():
 data=mp.extract(args);cloud=GaussianModel(data.sh_degree)
 scene=Scene(data,cloud,load_iteration=args.iteration,shuffle=False)
 deform=DeformModel(data.is_blender,data.is_6dof);deform.load_weights(data.model_path,args.iteration)
 deform.deform.eval()
 camera=min(scene.getTestCameras(),key=lambda c:(abs(float(c.fid)-.5),c.image_name))
 output=Path(data.model_path)/'fixed_video';output.mkdir(exist_ok=False)
 times=np.linspace(0,1,120)
 bg=torch.tensor([1,1,1] if data.white_background else [0,0,0],dtype=torch.float32,device='cuda')
 writer=imageio.get_writer(str(output/'video.mp4'),fps=24,quality=8,macro_block_size=2)
 try:
  for t in times:
   xyz=cloud.get_xyz;time=xyz.new_full((len(xyz),1),float(t))
   rgb=render(camera,cloud,pp.extract(args),bg,*deform.step(xyz.detach(),time),data.is_6dof)['render']
   writer.append_data((rgb.clamp(0,1).permute(1,2,0).cpu().numpy()*255).astype(np.uint8))
 finally:writer.close()
 (output/'manifest.json').write_text(json.dumps({'model':data.model_path,'iteration':args.iteration,
  'camera':camera.image_name,'camera_time':float(camera.fid),'times':times.tolist(),
  'position_config':deform.motion.config,'note':'One camera, 120 rendered times; no training.'},indent=2)+'\n')
 print('Fixed-camera video:',output/'video.mp4')

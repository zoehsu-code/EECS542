# Controlled D3G position-ODE branch

This branch starts directly from upstream D3G commit
`ac423728df780ee57a82025a6d7c4c7312fdf9bb`. It contains the original D3G source,
not the previous `flow_matched` training wrapper. Old experiment branches and
outputs are untouched. The original project README follows this section.

## What changes and what stays original

Production edits to existing source are limited to:

- `scene/deform_model.py`: route the position computation through a position-only
  adapter and save/load its mode metadata. Optimizer and LR methods are identical.
- `train.py`: add ONE line, `loss += deform.regularization(...)`, immediately before
  backward. It returns zero for baseline/ODE; only ODE+FM adds a penalty.

`utils/time_utils.py`, Gaussian representation/densification, argument defaults,
scene loading/shuffle, warm-up, opacity resets, optimizer update order,
save/test schedule, renderer, `render.py`, and `metrics.py` are byte-identical to
upstream. Tests enforce this and check the original optimizer/scheduler methods.
No 30k teacher fork, optimizer restoration, or sampling restart is used.

Modes:

| Mode | Position | Training objective |
|---|---|---|
| `direct` (default) | original D3G displacement | original RGB loss |
| `ode` | original position head interpreted as velocity and integrated | same RGB loss |
| `ode_fm` | identical to `ode` | RGB plus frozen-teacher local FM after 30k |

The original 8x256 PE/ReLU/skip network is reused; no separate velocity MLP.
Velocity is evaluated at the current integration position and physical time.
Rotation/scale remain the original direct outputs at canonical position and
target time. This difference in input semantics is part of the ODE formulation.
The default solver is midpoint with 8 intervals per normalized time unit.

**Initial condition:** following the selected design, ODE modes default to a
learned initial offset, `x(0)=x_c+g(x_c,0)`. The added 256->3 linear head shares the
D3G backbone, starts at zero, and adds 771 parameters (523,051 total deformation
parameters versus original 522,280). It affects the position branch only. This
is an explicitly documented additional head, not a claim of identical parameter
count. `D3G_INITIAL_CONDITION=canonical` disables it for a strict no-extra-head
ablation, but then x(0)=x_c remains enforced. ODE/FM always use the same choice.
First-frame adjustment is trained, not a replacement with a GT image.

## Submit on Great Lakes

Clone this branch into a NEW directory; do not switch or overwrite your old
experiment checkout:

```bash
git clone --branch feature/d3g-ode-only https://github.com/zoehsu-code/EECS542.git ~/EECS542-d3g-ode-only
cd ~/EECS542-d3g-ode-only
bash ode_only/submit_hook.sh
```

The script reuses your existing shared environment activation from
`$SCRATCH/eecs542/config/environments.sh` and the already compiled CUDA extensions.
Its default Hook input is `/home/$USER/Deformable-3D-Gaussians/data/hook`.
It creates a new immutable source snapshot and run-local copy/link of data.
Only TWO jobs are queued, each one A40 / 4 CPUs / 32 GB / 8-hour limit:

1. ODE: original continuous training from iteration 1 to 40,000.
2. ODE+FM: the SAME seed/initialization, original continuous 40,000-iteration
   training; RGB-only until 30k, then add Local FM. It depends on ODE completion.

The frozen teacher is the ODE model's ORIGINAL 30k export (native D3G saves before
that iteration's optimizer update). M4 does not initialize from its final weights
or replay a partial optimizer resume: it starts from the same seed and follows the
same native schedule. Teacher weights, canonical points and learned initial map
are fixed; endpoints come only from those teacher trajectories, never GT motion.
The auxiliary random generator is separate from native camera sampling RNG.

Default upstream training details remain warm-up=3000, densify-until=15000,
opacity reset interval=3000, and original learning-rate schedules. This removes
the prior wrapper's extended 30k densification and branch sampling restart.
Native saved model checkpoints are retained at 7k/10k/20k/30k/40k. **This branch
retains native saving and does not contain the previous wrapper's full optimizer/
RNG recovery system.** Do not assume a timeout can resume exactly.

Both jobs run native held-out rendering and native PSNR/SSIM/LPIPS evaluation,
then a fixed-camera 120-frame time sweep. The printed new run directory contains:

```text
RUN/ode/results.json
RUN/ode_fm/results.json
RUN/MODE/test/ours_40000/renders/
RUN/MODE/fixed_video/video.mp4
RUN/MODE/fixed_video/manifest.json
RUN/MODE/deform/iteration_40000/position_mode.json
RUN/jobs.tsv
```

Each video uses one deterministic test camera near t=0.5, with only model time
changing. Its manifest records model path, mode, solver and initial condition.
No global download archive is reused. No new training has been run by the authoring
agent: results must come from the queued GPU jobs, not CPU tests.

The native metric implementation is deliberately unchanged, including its LPIPS
input normalization convention; do not directly combine its LPIPS values with
older `flow_matched/evaluate.py` results that passed `normalize=True`.

To run the unchanged baseline yourself in a fresh model directory:

```bash
D3G_POSITION_MODE=direct python train.py -s /absolute/hook -m /absolute/new_baseline --eval --is_blender -r 1
```

No baseline job is submitted automatically. Do not reinterpret direct-displacement
weights as ODE-trained weights. Each export records a mode sidecar and inference
reconstructs that configuration; explicit mode mismatches are rejected.

## CPU checks

```bash
python -m unittest discover -s tests_ode -v
```

Tests cover direct-mode equality and RNG preservation, learned initial-position
gradients, unchanged rotation/scale predictions, ODE gradients/convergence,
checkpoint mode restoration and independent teacher states. Source-scope checks
verify the original backbone, data reader, renderer, Gaussian code, defaults,
optimizer and scheduler. CUDA training and full reconstruction quality remain
unverified until actual jobs finish.

---

# Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction

## [Project page](https://ingra14m.github.io/Deformable-Gaussians/) | [Paper](https://arxiv.org/abs/2309.13101)

![Teaser image](assets/teaser.png)

This repository contains the official implementation associated with the paper "Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction".



## News

- **[5/26/2024]** [Lightweight-Deformable-GS](https://github.com/ingra14m/Lightweight-Deformable-GS) has been integrated into this repo. For the original version aligned with paper, please check the [paper](https://github.com/ingra14m/Deformable-3D-Gaussians/tree/paper) branch.
- **[5/24/2024]** An optimized version [Lightweight-Deformable-GS](https://github.com/ingra14m/Lightweight-Deformable-GS) has been released. It offers 50% reduced storage, 200% increased FPS, and no decrease in rendering metrics.
- **[2/27/2024]** Deformable-GS is accepted by CVPR 2024. Our another work, [SC-GS](https://yihua7.github.io/SC-GS-web/) (with higher quality, less points and faster FPS than vanilla 3D-GS), is also accepted. See you in Seattle.
- **[11/16/2023]** Full code and real-time viewer released.
- **[11/4/2023]** update the computation of LPIPS in metrics.py. Previously, the `lpipsPyTorch` was unable to execute on CUDA, prompting us to switch to the `lpips` library (~20x faster).
- **[10/25/2023]** update **real-time viewer** on project page. Many, many thanks to @[yihua7](https://github.com/yihua7) for implementing the real-time viewer adapted for Deformable-GS. Also, thanks to @[ashawkey](https://github.com/ashawkey) for releasing the original GUI.



## Dataset

In our paper, we use:

- synthetic dataset from [D-NeRF](https://www.albertpumarola.com/research/D-NeRF/index.html).
- real-world dataset from [NeRF-DS](https://jokeryan.github.io/projects/nerf-ds/) and [Hyper-NeRF](https://hypernerf.github.io/).
- The dataset in the supplementary materials comes from [DeVRF](https://jia-wei-liu.github.io/DeVRF/).

We organize the datasets as follows:

```shell
├── data
│   | D-NeRF 
│     ├── hook
│     ├── standup 
│     ├── ...
│   | NeRF-DS
│     ├── as
│     ├── basin
│     ├── ...
│   | HyperNeRF
│     ├── interp
│     ├── misc
│     ├── vrig
```

> I have identified an **inconsistency in the D-NeRF's Lego dataset**. Specifically, the scenes corresponding to the training set differ from those in the test set. This discrepancy can be verified by observing the angle of the flipped Lego shovel. To meaningfully evaluate the performance of our method on this dataset, I recommend using the **validation set of the Lego dataset** as the test set. See more in [D-NeRF dataset used in Deformable-GS](https://github.com/ingra14m/Deformable-3D-Gaussians/releases/tag/v0.1-pre-released)



## Pipeline

![Teaser image](assets/pipeline.png)



## Run

### Environment

```shell
git clone https://github.com/ingra14m/Deformable-3D-Gaussians --recursive
cd Deformable-3D-Gaussians

conda create -n deformable_gaussian_env python=3.7
conda activate deformable_gaussian_env

# install pytorch
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 --extra-index-url https://download.pytorch.org/whl/cu116

# install dependencies
pip install -r requirements.txt
```



### Train

**D-NeRF:**

```shell
python train.py -s path/to/your/d-nerf/dataset -m output/exp-name --eval --is_blender
```

**NeRF-DS/HyperNeRF:**

```shell
python train.py -s path/to/your/real-world/dataset -m output/exp-name --eval --iterations 20000
```

**6DoF Transformation:**

We have also implemented the 6DoF transformation of 3D-GS, which may lead to an improvement in metrics but will reduce the speed of training and inference.

```shell
# D-NeRF
python train.py -s path/to/your/d-nerf/dataset -m output/exp-name --eval --is_blender --is_6dof

# NeRF-DS & HyperNeRF
python train.py -s path/to/your/real-world/dataset -m output/exp-name --eval --is_6dof --iterations 20000
```

You can also **train with the GUI:**

```shell
python train_gui.py -s path/to/your/dataset -m output/exp-name --eval --is_blender
```

- click `start` to start training, and click `stop` to stop training.
- The GUI viewer is still under development, many buttons do not have corresponding functions currently. We plan to :
  - [ ] reload checkpoints from the pre-trained model.
  - [ ] Complete the functions of the other vacant buttons in the GUI.



### Render & Evaluation

```shell
python render.py -m output/exp-name --mode render
python metrics.py -m output/exp-name
```

We provide several modes for rendering:

- `render`: render all the test images
- `time`: time interpolation tasks for D-NeRF dataset
- `all`: time and view synthesis tasks for D-NeRF dataset
- `view`: view synthesis tasks for D-NeRF dataset
- `original`: time and view synthesis tasks for real-world dataset



## Results

### D-NeRF Dataset

**Quantitative Results**

<img src="assets/results/D-NeRF/Quantitative.jpg" alt="Image1" style="zoom:50%;" />

**Qualitative Results**

 <img src="assets/results/D-NeRF/bouncing.gif" alt="Image1" style="zoom:25%;" />  <img src="assets/results/D-NeRF/hell.gif" alt="Image1" style="zoom:25%;" />  <img src="assets/results/D-NeRF/hook.gif" alt="Image3" style="zoom:25%;" />  <img src="assets/results/D-NeRF/jump.gif" alt="Image4" style="zoom:25%;" /> 

 <img src="assets/results/D-NeRF/lego.gif" alt="Image5" style="zoom:25%;" />  <img src="assets/results/D-NeRF/mutant.gif" alt="Image6" style="zoom:25%;" />  <img src="assets/results/D-NeRF/stand.gif" alt="Image7" style="zoom:25%;" />  <img src="assets/results/D-NeRF/trex.gif" alt="Image8" style="zoom:25%;" /> 

**400x400 Resolution**

|          | PSNR  | SSIM   | LPIPS (VGG) | FPS  | Mem   | Num. (k) |
| -------- | ----- | ------ | ----------- | ---- | ----- | -------- |
| bouncing | 41.46 | 0.9958 | 0.0046      | 112  | 13.16 | 55622    |
| hell     | 42.11 | 0.9885 | 0.0153      | 375  | 3.72  | 15733    |
| hook     | 37.77 | 0.9897 | 0.0103      | 128  | 11.74 | 49613    |
| jump     | 39.10 | 0.9930 | 0.0090      | 217  | 6.81  | 28808    |
| mutant   | 43.73 | 0.9969 | 0.0029      | 124  | 11.45 | 48423    |
| standup  | 45.38 | 0.9967 | 0.0032      | 210  | 5.94  | 25102    |
| trex     | 38.40 | 0.9959 | 0.0041      | 85   | 18.6  | 78624    |
| Average  | 41.14 | 0.9938 | 0.0070      | 179  | 10.20 | 43132    |

### NeRF-DS Dataset

<img src="assets/results/NeRF-DS/Quantitative.jpg" alt="Image1" style="zoom:50%;" />

See more visualization on our [project page](https://ingra14m.github.io/Deformable-Gaussians/).



### HyperNeRF Dataset

Since the **camera pose** in HyperNeRF is less precise compared to NeRF-DS, we use HyperNeRF as a reference for partial visualization and the display of Failure Cases, but do not include it in the calculation of quantitative metrics. The results of the HyperNeRF dataset can be viewed on the [project page](https://ingra14m.github.io/Deformable-Gaussians/).



### Real-Time Viewer

https://github.com/ingra14m/Deformable-3D-Gaussians/assets/63096187/ec26d0b9-c126-4e23-b773-dcedcf386f36



## Acknowledgments

We sincerely thank the authors of [3D-GS](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), [D-NeRF](https://www.albertpumarola.com/research/D-NeRF/index.html), [HyperNeRF](https://hypernerf.github.io/), [NeRF-DS](https://jokeryan.github.io/projects/nerf-ds/), and [DeVRF](https://jia-wei-liu.github.io/DeVRF/), whose codes and datasets were used in our work. We thank [Zihao Wang](https://github.com/Alen-Wong) for the debugging in the early stage, preventing this work from sinking. We also thank the reviewers and AC for not being influenced by PR, and fairly evaluating our work. This work was mainly supported by ByteDance MMLab.




## BibTex

```
@article{yang2023deformable3dgs,
    title={Deformable 3D Gaussians for High-Fidelity Monocular Dynamic Scene Reconstruction},
    author={Yang, Ziyi and Gao, Xinyu and Zhou, Wen and Jiao, Shaohui and Zhang, Yuqing and Jin, Xiaogang},
    journal={arXiv preprint arXiv:2309.13101},
    year={2023}
}
```

And thanks to the authors of [3D Gaussians](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) for their excellent code, please consider also cite this repository:

```
@Article{kerbl3Dgaussians,
      author       = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
      title        = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
      journal      = {ACM Transactions on Graphics},
      number       = {4},
      volume       = {42},
      month        = {July},
      year         = {2023},
      url          = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}
```


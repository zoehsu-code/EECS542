# D3G baseline on the spotted sphere

This baseline measures how well Deformable 3D Gaussians (D3G) renders moving texture at held-out times using RGB supervision. The four sphere landmarks are used for evaluation context. The training command reads D-NeRF-format images and camera metadata.

## Run on Great Lakes

Reuse the CUDA environment and GPU allocation used for the D3G Hook run. The upstream [D3G checkout](https://github.com/ingra14m/Deformable-3D-Gaussians) is a separate dependency. Set `D3G_CHECKOUT` to its absolute path. From the root of this project:

```bash
python -m pip install -r baselines/d3g/requirements.txt
python baselines/d3g/generate_spotted_sphere.py "$HOME/eecs542_data/spotted_sphere"
bash baselines/d3g/run.sh "$D3G_CHECKOUT" "$HOME/eecs542_data/spotted_sphere" \
    "$PWD/runs/spotted_sphere_d3g_5k" 5000
```

The generator expects a fresh dataset path. The sphere has 21 train, 20 validation, and 19 test frames. The first 5,000 steps check data loading, learned deformation, rendering, and evaluation. Use a fresh directory for a longer training run. Run this inside a GPU job and keep the upstream default black background and full image resolution.

## Outputs

Under the run's `evaluation/` directory:

- `comparison.mp4` pairs ground truth and D3G renders in timestamp order.
- `metrics.json` contains mean per-frame RGB PSNR and each spot's mean pixel error on detections, detection counts, and miss rate. Exact-match frames are counted separately and the mean PSNR field is null if any frame has infinite PSNR.
- `per_frame.csv` contains each frame and spot's reference and predicted centroids and pixel error. Missing predictions have blank coordinates and error.

Spot centroids come from the same color segmentation applied to predicted and ground-truth images. The reported errors measure rendered 2D appearance. Compare error and miss rate together. The evaluator matches saved references to the original test frames by exact RGB pixels and requires every test frame exactly once, so modified or resized reference images are rejected.

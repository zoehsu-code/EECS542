"""Render learned dynamics with ONE fixed camera; no training or test-view montage."""
import argparse
import gc
import math
from pathlib import Path

from common import dump, open_model, read
from predict import pose


def time_grid(start, end, count):
    if count < 2 or not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end <= 1):
        raise ValueError('At least two frames and ordered normalized times required')
    return [start + (end-start)*i/(count-1) for i in range(count)]


def select_camera(scene, name=None):
    cameras = scene.getTestCameras()
    if name is not None:
        matches = [cam for cam in cameras if cam.image_name == name]
        if len(matches) != 1:
            raise ValueError('Expected exactly one matching test camera: ' + name)
        return matches[0]
    return min(cameras, key=lambda cam: (abs(float(cam.fid.item())-.5), cam.image_name))


def render_sequence(camera, cloud, deform, pipe, bg, times, render, save_frame):
    # The camera object, intrinsics, extrinsics and projection never change.
    # Only the timestamp supplied to the deformation model changes.
    for index, time in enumerate(times):
        image = render(camera, cloud, pipe, bg, *pose(deform, cloud, time))['render']
        save_frame(index, time, image)


def stream_mp4(path, frames, fps):
    import imageio_ffmpeg
    import numpy as np
    writer = None
    try:
        for frame in frames:
            if writer is None:
                writer = imageio_ffmpeg.write_frames(str(path), frame.size, fps=fps,
                    codec='libx264', pix_fmt_in='rgb24', pix_fmt_out='yuv420p',
                    quality=8, macro_block_size=2, output_params=['-movflags', '+faststart'])
                writer.send(None)
            writer.send(np.asarray(frame.convert('RGB')))
    finally:
        if writer is not None:
            writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkout', 'run', 'output'):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument('--iteration', type=int, default=40000)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--fps', type=int, default=24)
    parser.add_argument('--camera', help='Optional recorded test camera image_name')
    args = parser.parse_args()
    if args.frames < 2 or not 1 <= args.fps <= 60:
        parser.error('At least two frames and FPS between 1 and 60 required')
    import torch
    from torchvision.utils import save_image
    from PIL import Image, ImageDraw, ImageFont
    if not torch.cuda.is_available():
        parser.error('Rendering requires a GPU allocation and the trained environment')
    args.output.mkdir(parents=True, exist_ok=False)
    chosen, times, signature = args.camera, None, None
    configs = {method: read(args.run/method/'ode.json') for method in ('m3','m4')}
    with torch.no_grad():
        for method in ('m3', 'm4'):
            scene, cloud, deform, pipe, bg = open_model(args.checkout, args.run/'data', args.run/method, args.iteration)
            from gaussian_renderer import render
            camera = select_camera(scene, chosen)
            chosen = camera.image_name
            train_times = sorted(float(cam.fid.item()) for cam in scene.getTrainCameras())
            current_times = time_grid(train_times[0], train_times[-1], args.frames)
            current_signature = {'width': camera.image_width, 'height': camera.image_height,
                'FoVx': camera.FoVx, 'FoVy': camera.FoVy,
                'world_view_transform': camera.world_view_transform.cpu().tolist(),
                'full_proj_transform': camera.full_proj_transform.cpu().tolist()}
            if times is None:
                times, signature = current_times, current_signature
                save_image(camera.original_image[:3], args.output/'reference_gt.png')
                dump(args.output/'camera.json', {'camera': chosen, 'reference_gt_time': float(camera.fid.item()),
                    **signature, 'train_time_range': [times[0], times[-1]],
                    'note': 'reference_gt.png is one observed image, not a dynamic GT sequence.'})
            elif current_times != times or current_signature != signature:
                raise ValueError('Models do not use identical camera geometry and training time range')
            destination = args.output/method/'rgb'
            destination.mkdir(parents=True)
            rows = []
            def save_frame(index, time, image):
                filename = f'{index:05d}.png'
                save_image(image, destination/filename)
                rows.append({'filename': filename, 'time': time})
                if index % 20 == 0:
                    print(method, index+1, '/', args.frames, 't=', round(time, 4), flush=True)
            render_sequence(camera, cloud, deform, pipe, bg, times, render, save_frame)
            dump(args.output/method/'frames.json', {'camera': chosen, 'iteration': args.iteration, 'frames': rows})
            del scene, cloud, deform, pipe, bg, camera
            gc.collect(); torch.cuda.empty_cache()
    font = ImageFont.load_default()
    def images(method, annotate=False):
        for index, time in enumerate(times):
            with Image.open(args.output/method/'rgb'/f'{index:05d}.png') as source:
                image = source.convert('RGB')
            if annotate:
                canvas = Image.new('RGB', (image.width, image.height+56), 'white')
                canvas.paste(image, (0, 56))
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 4), f'{method.upper()} iteration {args.iteration} | fixed camera', fill='black', font=font)
                architecture = configs[method].get('velocity_architecture','compact')
                draw.text((8, 22), f'{args.run.name} | {architecture}', fill='black', font=font)
                draw.text((8, 39), f't={time:.3f}', fill='black', font=font)
                yield canvas
            else:
                yield image
    for method in ('m3', 'm4'):
        stream_mp4(args.output/(method+'.mp4'), images(method, True), args.fps)
    def comparison():
        for left, right in zip(images('m3', True), images('m4', True)):
            canvas = Image.new('RGB', (left.width+right.width, left.height), 'white')
            canvas.paste(left, (0, 0)); canvas.paste(right, (left.width, 0))
            yield canvas
    stream_mp4(args.output/'comparison.mp4', comparison(), args.fps)
    # Small preview only; full-resolution results remain in MP4/PNG.
    previews = []
    stride = 2
    for index, frame in enumerate(comparison()):
        if index % stride == 0:
            frame.thumbnail((1000, 400))
            previews.append(frame)
    previews[0].save(args.output/'comparison.gif', save_all=True, append_images=previews[1:],
                     duration=round(1000*stride/args.fps), loop=0)
    dump(args.output/'manifest.json', {'source_run': str(args.run), 'iteration': args.iteration,
        'camera': chosen, 'frames': args.frames, 'fps': args.fps, 'times': times,
        'methods': ['m3', 'm4'], 'model_configs': configs, 'type': 'fixed_camera_dense_time_render',
        'note': 'Only model time varies. No retraining, camera motion, image interpolation or invented GT. '
                'Playback speed is illustrative; replay boundary is not model motion.'})
    print('Fixed-camera video:', args.output/'comparison.mp4', flush=True)


if __name__ == '__main__':
    main()

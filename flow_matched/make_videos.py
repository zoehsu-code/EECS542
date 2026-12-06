"""Create synchronized test-split videos from saved predictions, with no GPU work."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess


def read(path):
    return json.loads(path.read_text())


def aligned_frames(run, methods=('m1', 'm2', 'm3', 'm4'), require_uniform=True):
    """Match identities and timestamps; never assume camera export order matches."""
    manifests = {method: read(run / method / 'prediction/frames.json')
                 for method in methods}
    if any(m['split'] != 'test' for m in manifests.values()):
        raise ValueError('Expected held-out test predictions for every method.')
    frames = sorted(manifests[methods[0]]['frames'], key=lambda r: r['time'])
    if any(not math.isfinite(r['time']) for r in frames):
        raise ValueError('Nonfinite frame timestamp')
    maps = {}
    for method, manifest in manifests.items():
        lookup = {r['name']: r for r in manifest['frames']}
        if len(lookup) != len(manifest['frames']) or set(lookup) != {r['name'] for r in frames}:
            raise ValueError('Duplicate or mismatched frame identities: ' + method)
        if any(not math.isclose(lookup[r['name']]['time'], r['time'], abs_tol=1e-6) for r in frames):
            raise ValueError('Mismatched timestamps: ' + method)
        maps[method] = lookup
    if len(frames) < 2:
        raise ValueError('At least two saved frames are required.')
    differences = [b['time']-a['time'] for a, b in zip(frames, frames[1:])]
    if require_uniform and (min(differences) <= 0 or any(not math.isclose(dt, differences[0], rel_tol=1e-4, abs_tol=1e-6) for dt in differences)):
        raise ValueError('Constant-FPS video requires uniformly spaced distinct test timestamps.')
    return frames, maps, manifests


def encode_mp4(path, frames, fps):
    import imageio_ffmpeg
    width, height = frames[0].size
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-loglevel', 'error',
               '-f', 'rawvideo', '-vcodec', 'rawvideo', '-pix_fmt', 'rgb24',
               '-s', f'{width}x{height}', '-r', str(fps), '-i', '-', '-an',
               '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
               '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-movflags', '+faststart', str(path)]
    # Log to a temporary file to avoid a blocked stderr pipe while feeding frames.
    import tempfile
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        try:
            for frame in frames:
                process.stdin.write(frame.convert('RGB').tobytes())
            process.stdin.close()
            code = process.wait()
        except BaseException:
            process.stdin.close()
            process.wait()
            raise
        if code:
            errors.seek(0)
            raise RuntimeError(errors.read().decode(errors='replace'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', type=Path, nargs='?')
    parser.add_argument('--run', type=Path, help='One existing run without a suite index')
    parser.add_argument('--scene', default='hook')
    parser.add_argument('--methods', nargs='+', choices=['m1', 'm2', 'm3', 'm4'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=int, default=10, help='Presentation speed, not measured inference FPS.')
    args = parser.parse_args()
    if not 1 <= args.fps <= 60:
        parser.error('FPS must be between 1 and 60.')
    if (args.suite is None) == (args.run is None):
        parser.error('Provide either a suite directory or --run, exclusively.')
    methods = args.methods or (['m3', 'm4'] if args.run else ['m1', 'm2', 'm3', 'm4'])
    if len(set(methods)) != len(methods):
        parser.error('Methods must be distinct.')
    from PIL import Image, ImageDraw, ImageFont
    import imageio_ffmpeg
    imageio_ffmpeg.get_ffmpeg_exe()  # Fail early if the existing encoder is unavailable.
    args.output.mkdir(parents=True, exist_ok=False)
    if args.run:
        runs = [{'motion': args.scene, 'run_directory': str(args.run)}]
    else:
        with (args.suite / 'runs.tsv').open() as stream:
            runs = list(csv.DictReader(stream, delimiter='\t'))
    font = ImageFont.load_default()
    titles = {'m1': 'M1 D3G', 'm2': 'M2 ReMatching', 'm3': 'M3 Neural ODE', 'm4': 'M4 ODE + Local FM'}
    labels = [('GT', methods[0], 'gt')] + [(titles[m], m, 'rgb') for m in methods]
    for entry in runs:
        run = Path(entry['run_directory'])
        frames, maps, manifests = aligned_frames(run, methods, require_uniform=args.run is None)
        destination = args.output / entry['motion']
        destination.mkdir()
        sequences = {label: [] for label, _, _ in labels}
        comparison = []
        dimensions = None
        for frame in frames:
            panels = []
            for label, method, kind in labels:
                filename = maps[method][frame['name']]['filename']
                with Image.open(run / method / 'prediction' / kind / filename) as source:
                    image = source.convert('RGB')
                if dimensions is None:
                    dimensions = image.size
                if image.size != dimensions:
                    raise ValueError('Image sizes differ; refusing to rescale results.')
                sequences[label].append(image)
                panel = Image.new('RGB', (image.width, image.height+48), 'white')
                panel.paste(image, (0, 32))
                draw = ImageDraw.Draw(panel)
                draw.text((6, 4), label, fill='black', font=font)
                subtitle = 'ground truth' if kind == 'gt' else 'iteration ' + str(manifests[method]['iteration'])
                draw.text((6, 18), subtitle, fill='black', font=font)
                draw.text((6, image.height+34), f"test t={frame['time']:.3f}", fill='black', font=font)
                panels.append(panel)
            canvas = Image.new('RGB', (sum(p.width for p in panels), panels[0].height), 'white')
            x = 0
            for panel in panels:
                canvas.paste(panel, (x, 0)); x += panel.width
            comparison.append(canvas)
        encode_mp4(destination / 'comparison.mp4', comparison, args.fps)
        comparison[0].save(destination / 'comparison.gif', save_all=True,
                           append_images=comparison[1:], duration=1000//args.fps, loop=0)
        for (label, method, kind) in labels:
            name = 'gt' if kind == 'gt' else method
            encode_mp4(destination / (name+'.mp4'), sequences[label], args.fps)
        (destination / 'manifest.json').write_text(json.dumps({
            'motion': entry['motion'], 'source_run': str(run), 'split': 'test', 'methods': methods,
            'sequence_type': 'saved_test_views',
            'playback_fps': args.fps, 'frames': frames,
            'iterations': {m: v['iteration'] for m, v in manifests.items()},
            'note': 'Saved test frames only. No interpolation, retraining or new rendering. '
                    'Playback FPS is a presentation setting, not model inference speed. '
                    'The jump from the final frame back to the first is a replay boundary. '
                    'Single-run mode presents sorted test views: camera poses and time gaps may vary; '
                    'it is not a newly rendered fixed-camera continuous-time trajectory.'
        }, indent=2)+'\n')
        print(destination / 'comparison.mp4', flush=True)
    print('Videos:', args.output.resolve())


if __name__ == '__main__':
    main()

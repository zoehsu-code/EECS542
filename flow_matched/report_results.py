"""CPU-only report of existing corrected tracks, images and solver sweeps."""
import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    if not rows:
        raise ValueError('No rows for ' + str(path))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def displacement_series(tracks, landmarks):
    """Compare fixed identities using reference and target visibility masks."""
    import numpy as np
    lookup = {Path(row['file_path']).stem: row for row in landmarks}
    reference = {p['id']: p for p in lookup[tracks['reference']]['points']}
    initial = dict(zip(tracks['ids'], tracks['reference_xyz']))
    series = []
    for row in sorted(tracks['tracks'], key=lambda r: r['time']):
        truth = {p['id']: p for p in lookup[row['name']]['points']}
        for key, point in zip(tracks['ids'], row['xyz']):
            if reference[key]['visible'] and truth[key]['visible']:
                pred = np.asarray(point) - initial[key]
                gt = np.asarray(truth[key]['xyz']) - reference[key]['xyz']
                series.append({'time': row['time'], 'id': key, 'pred': pred, 'gt': gt})
    if not series:
        raise ValueError('No valid reference/target landmark pairs')
    return series


def motion_diagnostics(series):
    import numpy as np
    pred = np.stack([r['pred'] for r in series])
    gt = np.stack([r['gt'] for r in series])
    pred_rms = float(np.sqrt(np.mean(np.sum(pred ** 2, axis=1))))
    gt_rms = float(np.sqrt(np.mean(np.sum(gt ** 2, axis=1))))
    return {'pred_displacement_rms': pred_rms, 'gt_displacement_rms': gt_rms,
            'motion_amplitude_ratio': pred_rms / gt_rms if gt_rms > 1e-12 else None,
            'static_displacement_epe': float(np.linalg.norm(gt, axis=1).mean()),
            'valid_reference_target_pairs': len(series)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    # Refuse overwrites and never touch original results.
    args.output.mkdir(parents=True, exist_ok=False)
    standard, budgets, diagnostics = [], [], []
    with (args.suite / 'runs.tsv').open() as stream:
        runs = list(csv.DictReader(stream, delimiter='\t'))
    for entry in runs:
        motion, run = entry['motion'], Path(entry['run_directory'])
        landmarks = read(run / 'data/landmarks.json')
        figure, axes = plt.subplots(4, 3, figsize=(13, 11), sharex=True, sharey='col', squeeze=False)
        image_figure, image_axes = plt.subplots(5, 3, figsize=(9, 13), squeeze=False)
        for index, method in enumerate(('m1', 'm2', 'm3', 'm4')):
            model = run / method
            corrected = model / 'motion_fix_v2'
            metrics = read(corrected / 'standard/metrics.json')
            if metrics.get('motion_export_version') != 'direct_attributes_v2':
                raise ValueError('Unverified motion metrics: ' + str(model))
            runtime = read(model / 'runtime.json') if (model / 'runtime.json').is_file() else {}
            standard.append({'motion': motion, 'method': method, **runtime,
                **{k: v for k, v in metrics.items() if not isinstance(v, (dict, list))},
                **{k: v for k, v in metrics.get('efficiency', {}).items()
                   if not isinstance(v, (dict, list))}})
            series = displacement_series(read(corrected / 'standard/tracks.json'), landmarks)
            diagnostics.append({'motion': motion, 'method': method, **motion_diagnostics(series),
                                'measured_displacement_epe': metrics['displacement_3d_epe']})
            ids = sorted({row['id'] for row in series}, key=str)
            for key_index, key in enumerate(ids):
                samples = [r for r in series if r['id'] == key]
                color = 'C' + str(key_index % 10)
                for dim in range(3):
                    axis = axes[index, dim]
                    axis.plot([r['time'] for r in samples], [r['gt'][dim] for r in samples],
                              '--', color=color, label=f'{key} GT')
                    axis.plot([r['time'] for r in samples], [r['pred'][dim] for r in samples],
                              color=color, label=f'{key} predicted')
                    axis.set_title(f'{method.upper()} displacement {"xyz"[dim]}')
                    axis.set_ylabel('Sphere radii')
            # Same frame identities across methods, independent of camera order.
            manifest = read(model / 'prediction/frames.json')
            frame_map = {r['name']: (i, r) for i, r in enumerate(manifest['frames'])}
            if index == 0:
                ordered = sorted(manifest['frames'], key=lambda r: r['time'])
                chosen = [ordered[i]['name'] for i in (0, len(ordered)//2, len(ordered)-1)]
            for col, name in enumerate(chosen):
                i, frame = frame_map[name]
                filename = frame['filename']
                for row_index, kind in [(index + 1, 'rgb')] + ([(0, 'gt')] if index == 0 else []):
                    with Image.open(model / 'prediction' / kind / filename) as image:
                        image_axes[row_index, col].imshow(image)
                    image_axes[row_index, col].set_title(f'{"GT" if row_index == 0 else method.upper()} t={frame["time"]:.3f}')
            if method in ('m3', 'm4'):
                with (corrected / 'budgets.csv').open() as stream:
                    rows = list(csv.DictReader(stream))
                if {int(r['steps']) for r in rows} != {1, 2, 5, 10, 20, 50}:
                    raise ValueError('Incomplete six-budget sweep: ' + str(model))
                budgets.extend({'motion': motion, **row} for row in rows)
        for axis in axes[-1]:
            axis.set_xlabel('Normalized time')
        axes[0, -1].legend(fontsize=7)
        figure.suptitle(motion + ': displacement relative to each model reference; dashed = GT')
        figure.tight_layout()
        figure.savefig(args.output / (motion + '_trajectories.png'), dpi=160)
        plt.close(figure)
        for axis in image_axes.flat:
            axis.axis('off')
        image_figure.tight_layout()
        image_figure.savefig(args.output / (motion + '_images.png'), dpi=130)
        plt.close(image_figure)
        figure, axes = plt.subplots(2, 3, figsize=(13, 7))
        keys = [('psnr_db', 'PSNR (dB)'), ('displacement_3d_epe', 'Displacement EPE'),
                ('velocity_rmse', 'Velocity RMSE'), ('integration_rmse', 'Integration RMSE'),
                ('mean_inference_seconds', 'Inference (ms)'), ('lpips_vgg', 'LPIPS')]
        for method in ('m3', 'm4'):
            rows = sorted([r for r in budgets if r['motion'] == motion and r['method'] == method],
                          key=lambda r: float(r['mean_nfe']))
            for axis, (key, label) in zip(axes.flat, keys):
                scale = 1000 if key == 'mean_inference_seconds' else 1
                axis.plot([float(r['mean_nfe']) for r in rows],
                          [float(r[key])*scale for r in rows], 'o-', label=method.upper())
                if key == 'integration_rmse':
                    axis.plot([float(r['mean_nfe']) for r in rows],
                              [float(r['reference_convergence_rmse']) for r in rows],
                              '--', label=method.upper() + ' reference difference')
                axis.set(xlabel='Measured NFE', ylabel=label, xscale='log')
                axis.legend(fontsize=7)
        figure.suptitle(motion + ': existing Euler step budgets')
        figure.tight_layout()
        figure.savefig(args.output / (motion + '_budgets.png'), dpi=160)
        plt.close(figure)
    write_csv(args.output / 'standard_metrics.csv', standard)
    write_csv(args.output / 'budgets.csv', budgets)
    write_csv(args.output / 'motion_diagnostics.csv', diagnostics)
    (args.output / 'README.txt').write_text(
        'Existing checkpoints/results only; no training or GPU rendering.\n'
        'Trajectory plots: fixed landmark IDs, reference/target visibility masks; '
        'each model uses its recorded reference. Lines connect visible samples; invisible intervals are unobserved.\n'
        'Amplitude ratio near zero indicates little predicted displacement at these queries, '
        'not proof of how RGB is explained internally. Static EPE uses the SAME GT visibility mask.\n'
        'Absolute position error also includes reference binding error. '
        'Local path straightness does not imply correct motion.\n'
        'Integration RMSE is numerical error against a model reference, not GT motion. '
        'Reference convergence differences limit interpretation.\n'
        'Timings are reused measurements, not fresh benchmarks. '
        'One seed; no significance claims. Teacher cost is excluded from branch training timings.\n')
    print('Report:', args.output.resolve())
    print('motion / method / amplitude ratio / static EPE / measured EPE')
    for row in diagnostics:
        print(row['motion'], row['method'], f"{row['motion_amplitude_ratio']:.4f}" if row['motion_amplitude_ratio'] is not None else 'undefined',
              f"{row['static_displacement_epe']:.4f}", f"{row['measured_displacement_epe']:.4f}")


if __name__ == '__main__':
    main()

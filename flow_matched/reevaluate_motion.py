"""Correct exported sphere tracks from existing weights; no training or RGB rerender."""
import argparse
import shutil
from pathlib import Path
import torch

from common import dump, open_model, read
from evaluate import evaluate_tracks, write_csv
from predict import sphere_tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkout', 'dataset', 'run', 'output'):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    if not (args.dataset / 'landmarks.json').is_file():
        parser.error('This correction requires the sphere landmark annotations.')
    sources = [('standard', args.run / 'prediction', args.run / 'evaluation')]
    sweep = args.run / 'sweep'
    if sweep.is_dir():
        sources += [(p.name, p / 'prediction', p / 'evaluation') for p in sorted(sweep.iterdir())
                    if p.is_dir() and (p / 'evaluation/metrics.json').is_file()]
    if any(not (prediction / 'frames.json').is_file() or not (evaluation / 'metrics.json').is_file()
           for _, prediction, evaluation in sources):
        parser.error('Source prediction/evaluation files are incomplete; finish the original jobs first.')
    versions = {read(prediction / 'frames.json')['iteration'] for _, prediction, _ in sources}
    if len(versions) != 1:
        parser.error('All source evaluations must use the same checkpoint iteration.')
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.no_grad():
        scene, cloud, deform, pipe, bg = open_model(args.checkout, args.dataset, args.run, versions.pop())
        default = dict(deform.solver_config) if hasattr(deform, 'solver_config') else None
        budget_rows = []
        for name, prediction, evaluation in sources:
            manifest = read(prediction / 'frames.json')
            old = read(evaluation / 'metrics.json')
            if default is not None:
                settings = old.get('efficiency', {}).get('solver_config', default)
                deform.solver_config.clear()
                deform.solver_config.update(settings)
            target = args.output / name
            target.mkdir()
            sphere_tracks(args.dataset, target, scene, cloud, deform, pipe, bg, manifest['frames'])
            tracks = read(target / 'tracks.json')
            motion, rows = evaluate_tracks(args.dataset, tracks, manifest['split'], manifest['frames'])
            corrected = {**old, **motion, 'motion_export_version': tracks['attribute_renderer'],
                         'motion_corrected_from': str(evaluation),
                         'reused_rgb_and_efficiency': True}
            dump(target / 'metrics.json', corrected)
            write_csv(target / 'tracks.csv', ['frame', 'time', 'id', 'pred_x', 'pred_y', 'pred_z',
                      'gt_x', 'gt_y', 'gt_z', '3d_epe'], rows)
            shutil.copyfile(prediction / 'frames.json', target / 'frames.json')
            print(name, {key: motion[key] for key in ['displacement_3d_epe', 'trajectory_rmse', 'velocity_rmse']}, flush=True)
            if name != 'standard':
                settings = old['efficiency']['solver_config']
                budget_rows.append({**corrected, **corrected.get('efficiency', {}),
                                   'method': read(args.run / 'run.json')['method'],
                                   'solver': settings['method'], 'steps': settings['intervals']})
        if budget_rows:
            import csv
            with (args.run / 'sweep/budgets.csv').open() as file:
                fields = next(csv.reader(file))
            with (args.output / 'budgets.csv').open('w', newline='') as file:
                writer = csv.DictWriter(file, fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(budget_rows)


if __name__ == '__main__':
    main()

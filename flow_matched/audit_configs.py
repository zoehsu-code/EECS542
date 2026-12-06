"""Read-only audit of checkout defaults and saved run evidence. No CUDA or training."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess


def defaults(path, class_name):
    tree = ast.parse(path.read_text())
    result = {}
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    for node in init.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == 'self':
                try:
                    result[target.attr.lstrip('_')] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
    return result


def read(path):
    return json.loads(path.read_text())


def namespace(path):
    # Upstream saves Namespace(...) text, not JSON. Parse literals, NEVER eval.
    node = ast.parse(path.read_text(), mode='eval').body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != 'Namespace' or node.args:
        raise ValueError('Expected a literal argparse Namespace')
    return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg is not None}


def vertex_count(path):
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        for _ in range(200):
            line = stream.readline().decode('ascii').strip()
            if line.startswith('element vertex '):
                return int(line.split()[-1])
            if line == 'end_header':
                break
    return None


def checkout(path):
    files = ['arguments/__init__.py', 'train.py', 'utils/time_utils.py',
             'scene/gaussian_model.py', 'scene/dataset_readers.py', 'gaussian_renderer/__init__.py']
    def git(*args):
        return subprocess.check_output(['git', '-C', str(path), *args], text=True).strip()
    return {'path': str(path), 'revision': git('rev-parse', 'HEAD'),
            'tracked_changes': git('status', '--porcelain', '--untracked-files=no'),
            'sha256': {name: hashlib.sha256((path/name).read_bytes()).hexdigest() for name in files},
            'optimization_defaults': defaults(path/'arguments/__init__.py', 'OptimizationParams'),
            'rematching_config': (path/'rematching/arguments.conf').read_text() if (path/'rematching/arguments.conf').is_file() else None,
            'data_defaults': defaults(path/'arguments/__init__.py', 'ModelParams')}


def stage(path, upstream_defaults):
    metadata = read(path/'run.json')
    effective = dict(upstream_defaults)
    effective.update(iterations=metadata['iterations'], warm_up=metadata['warmup'])
    if metadata['method'] in ('m3', 'm4'):
        effective['densify_until_iter'] = (0 if metadata.get('base_run') else
            metadata.get('densify_until') if metadata.get('densify_until') is not None else metadata['iterations'])
    checkpoint = read(path/'checkpoint.json') if (path/'checkpoint.json').is_file() else None
    iteration = checkpoint['iteration'] if checkpoint else metadata['iterations']
    return {'path': str(path), 'saved_run': metadata,
            'saved_data_args': namespace(path/'cfg_args') if (path/'cfg_args').is_file() else None,
            'effective_optimization_inferred_from_wrapper_and_current_checkout': effective,
            'checkpoint': checkpoint,
            'final_gaussians': vertex_count(path/f'point_cloud/iteration_{iteration}/point_cloud.ply'),
            'ode': read(path/'ode.json') if (path/'ode.json').is_file() else None}


def fm_summary(path):
    log = path/'fm_loss.jsonl'
    if not log.is_file():
        return None
    # Bound memory while retaining the most recent records.
    from collections import deque
    rows = deque(maxlen=1000)
    for line in log.open():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    if not rows:
        return None
    weighted = sum(r['weight']*r['fm_loss'] for r in rows)/len(rows)
    recon = sum(r['reconstruction_loss'] for r in rows)/len(rows)
    return {'rows': len(rows), 'last_iteration': rows[-1]['iteration'],
            'mean_weighted_fm_loss': weighted, 'mean_reconstruction_loss': recon,
            'weighted_fm_over_reconstruction': weighted/recon if recon else None,
            'note': 'Loss scale ratio does not measure gradient influence.'}


def parameter_changes(run):
    import torch
    def load(path):
        return torch.load(path, map_location='cpu', weights_only=False)
    states = {'teacher': load(run/'teacher/deform/iteration_30000/deform.pth'),
              'm3': load(run/'m3/deform/iteration_40000/deform.pth'),
              'm4': load(run/'m4/deform/iteration_40000/deform.pth')}
    result = {}
    for a, b in [('teacher', 'm3'), ('teacher', 'm4'), ('m3', 'm4')]:
        for label, prefix in [('velocity', 'velocity.'), ('rotation_scale_backbone', None)]:
            keys = [k for k in states[a] if (k.startswith(prefix) if prefix else
                    not k.startswith('velocity.') and not k.startswith('gaussian_warp.'))]
            square = sum(float((states[a][k].double()-states[b][k].double()).square().sum()) for k in keys)
            norm = sum(float(states[a][k].double().square().sum()) for k in keys)
            result[a+' -> '+b+' / '+label] = {
                'absolute_l2': math.sqrt(square), 'relative_l2': math.sqrt(square/norm) if norm else None}
    return result


def discover_baselines(checkouts):
    # Only inspect shallow output configurations; do not scan point-cloud/image trees.
    import os
    found = []
    for checkout in checkouts:
        root = checkout/'output'
        if not root.is_dir():
            continue
        for current, folders, files in os.walk(root):
            current = Path(current)
            depth = len(current.relative_to(root).parts)
            folders[:] = [n for n in folders if n not in ('point_cloud','deform','train','test','renders','gt') and depth < 3]
            if 'cfg_args' not in files:
                continue
            try:
                saved = namespace(current/'cfg_args')
            except (ValueError, SyntaxError):
                continue
            if 'hook' in str(saved.get('source_path','')).lower():
                found.append({'path': str(current), 'saved_data_args': saved,
                    'run': read(current/'run.json') if (current/'run.json').is_file() else None,
                    'warning': 'cfg_args alone does not record optimization settings, seed or build provenance.'})
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('d3g', 'rematching', 'run'):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument('--extra-checkout', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    d3g, rm = checkout(args.d3g), checkout(args.rematching)
    stages = {name: stage(args.run/name, d3g['optimization_defaults']) for name in ('teacher','m3','m4')}
    matching_files = [name for name, digest in d3g['sha256'].items() if digest == rm['sha256'][name]]
    report = {'d3g': d3g, 'rematching': rm, 'identical_files': matching_files,
        'extra_checkouts': [checkout(p.resolve()) for p in args.extra_checkout if (p/'arguments/__init__.py').is_file()],
        'stages': stages, 'fm_last_1000': fm_summary(args.run/'m4'),
        'deformation_parameter_changes': parameter_changes(args.run),
        'historical_baseline_candidates': discover_baselines([args.d3g,args.rematching,*args.extra_checkout]),
        'limits': ['Current checkout defaults are not proof of historical launch overrides.',
                   'Old baseline optimization/build provenance may be missing.',
                   'This audit does not establish the cause of reconstruction artifacts.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print('Optimization defaults D3G == ReMatching:', d3g['optimization_defaults'] == rm['optimization_defaults'])
    print('Identical source files:', ', '.join(matching_files))
    for info in [d3g, rm, *report['extra_checkouts']]:
        print('Checkout:', info['path'], info['revision'], 'dirty=' + str(bool(info['tracked_changes'])))
    print('stage / iterations / densify_until / Gaussian count')
    for name, info in stages.items():
        opt = info['effective_optimization_inferred_from_wrapper_and_current_checkout']
        print(name, opt['iterations'], opt['densify_until_iter'], info['final_gaussians'])
    print('FM loss summary:', report['fm_last_1000'])
    for key, value in report['deformation_parameter_changes'].items():
        print(key, value)
    print('Historical Hook baseline candidates:')
    for candidate in report['historical_baseline_candidates']:
        print(candidate['path'])
    print('Full audit:', args.output.resolve())


if __name__ == '__main__':
    main()

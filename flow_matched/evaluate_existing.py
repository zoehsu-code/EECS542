"""Resume standard evaluation; preserve partial outputs before redoing them."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from common import read


def archive(path):
    if path.exists():
        path.rename(path.with_name(path.name + '.interrupted-' + str(time.time_ns())))


def completed_metrics(path):
    try:
        return read(path)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkout', 'dataset', 'run'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--iteration', type=int, required=True)
    parser.add_argument('--split', default='test', choices=['test', 'val'])
    args = parser.parse_args()
    prediction, evaluation = args.run/'prediction', args.run/'evaluation'
    metrics = evaluation/'metrics.json'
    saved = completed_metrics(metrics)
    if saved is not None:
        if saved['iteration'] != args.iteration or saved['split'] != args.split:
            raise ValueError('Completed evaluation uses a different checkpoint or split')
        print('Standard evaluation already complete:', evaluation)
        return
    archive(prediction); archive(evaluation)
    scripts = Path(__file__).parent
    subprocess.run([sys.executable, str(scripts/'predict.py'), str(args.checkout), str(args.dataset),
        str(args.run), str(prediction), '--iteration', str(args.iteration), '--split', args.split, '--diagnostics'], check=True)
    subprocess.run([sys.executable, str(scripts/'evaluate.py'), str(args.checkout), str(args.dataset),
        str(prediction), str(evaluation)], check=True)


if __name__ == '__main__':
    main()

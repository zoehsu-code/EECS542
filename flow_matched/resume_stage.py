"""Run/resume one controlled ODE stage under an exclusive run-directory lock."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from common import read
from recovery import latest


def main():
    # Same positional/options interface as train.py; training itself validates it.
    arguments = sys.argv[1:]
    if len(arguments) < 4:
        raise ValueError('Expected method checkout dataset output and training options')
    # Great Lakes /scratch paths resolve to /gpfs; run.json stores resolved paths.
    arguments[1:4] = [str(Path(value).resolve()) for value in arguments[1:4]]
    method, checkout, dataset, output = arguments[:4]
    output = Path(output)
    iteration = int(arguments[arguments.index('--iterations') + 1])
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / ('.' + output.name + '.lock')).open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() and any(output.iterdir()):
            metadata = read(output / 'run.json')
            expected = {'method': method, 'checkout': checkout, 'dataset': dataset, 'iterations': iteration}
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError('Stage identity changed; refuse to reuse ' + str(output))
            state = latest(output)
            if state is not None:
                arguments.append('--resume')
                print('Recovering', output, 'at iteration', state['iteration'], flush=True)
                del state
            elif (output / 'checkpoint.json').is_file() and read(output / 'checkpoint.json')['iteration'] == iteration:
                # Compatibility with final-only exports written before recovery support.
                if not ((output / f'point_cloud/iteration_{iteration}/point_cloud.ply').is_file()
                        and (output / f'deform/iteration_{iteration}/deform.pth').is_file()):
                    raise ValueError('Final-only checkpoint incomplete; inspect before proceeding.')
                print('Existing final-only stage complete:', output, flush=True)
                return
            else:
                # Interruption before the first interval cannot be resumed. Preserve
                # every file, then explicitly restart this stage (at most 999 steps).
                archive = output.with_name(output.name + '.before-first-checkpoint-' + str(time.time_ns()))
                output.rename(archive)
                print('No complete recovery point; retained startup files at', archive,
                      '; restarting this stage.', flush=True)
        subprocess.run([sys.executable, str(Path(__file__).with_name('train.py')), *arguments], check=True)


if __name__ == '__main__':
    main()

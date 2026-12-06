"""Package a completed fixed-camera render only after validating its source run."""
import argparse
import json
import os
from pathlib import Path
import tarfile
import uuid

REQUIRED = ('comparison.mp4', 'comparison.gif', 'm3.mp4', 'm4.mp4',
            'reference_gt.png', 'camera.json', 'manifest.json')


def validate(folder, run):
    metadata = json.loads((folder/'manifest.json').read_text())
    if Path(metadata['source_run']).resolve() != run.resolve():
        raise ValueError('Wrong source run in video manifest: ' + str(metadata['source_run']))
    if metadata.get('type') != 'fixed_camera_dense_time_render' or metadata.get('iteration') != 40000:
        raise ValueError('Expected a completed 40k fixed-camera reconstruction video')
    if any(not (folder/name).is_file() or (folder/name).stat().st_size == 0 for name in REQUIRED):
        raise ValueError('Incomplete fixed-camera video outputs: ' + str(folder))
    return metadata


def package(run, folder=None, output=None):
    run = run.resolve()
    if folder is None:
        candidates = sorted(run.glob('fixed_video_*/hook-fixed-camera/manifest.json'),
                            key=lambda p:p.stat().st_mtime, reverse=True)
        failures = []
        for manifest in candidates:
            try:
                validate(manifest.parent,run)
                folder = manifest.parent
                break
            except (ValueError,KeyError,OSError) as error:
                failures.append(str(error))
        if folder is None:
            raise ValueError('No completed video for this run; inspect render logs. ' + '; '.join(failures))
    folder = folder.resolve()
    metadata = validate(folder,run)
    output = output or run/f'hook-fixed-camera-{run.name}-{folder.parent.name}.tar'
    if output.exists():
        # Idempotently reuse only an archive that identifies this exact render.
        with tarfile.open(output,'r') as archive:
            name = f'hook-fixed-camera-{run.name}/manifest.json'
            saved = json.load(archive.extractfile(name))
            if saved != metadata:
                raise ValueError('Existing archive has different source metadata; choose another output path')
        return output
    temporary = output.with_name(output.name+'.'+uuid.uuid4().hex+'.tmp')
    output.parent.mkdir(parents=True,exist_ok=True)
    top = 'hook-fixed-camera-'+run.name
    try:
        with tarfile.open(temporary,'w') as archive:
            for name in REQUIRED:
                archive.add(folder/name,arcname=top+'/'+name)
            for method in ('m3','m4'):
                source = folder/method/'frames.json'
                if source.is_file():
                    archive.add(source,arcname=top+'/'+method+'/frames.json')
        os.replace(temporary,output)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--folder',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    output = package(args.run,args.folder,args.output)
    print('Verified source run:',args.run.resolve())
    print('Download archive:',output)
    user = os.environ.get('USER','YOUR_USER')
    print('Mac download: scp '+user+'@greatlakes.arc-ts.umich.edu:'+str(output)+' ~/Downloads/')


if __name__ == '__main__':
    main()

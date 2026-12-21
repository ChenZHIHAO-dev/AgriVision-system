"""Build one reviewed soft-mask cache, retaining every original train/val row."""
import argparse
from collections import Counter
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
import zipfile

from .foreground import SaliencyForeground
from .preprocessing.images import decode_rgb
from .teacher_features import confined, rows_for_plan, sha, write
from .review import has_accepted_reviewer


CODE = ('ml/agrivision_ml/foreground_cache.py', 'ml/agrivision_ml/review.py', 'ml/agrivision_ml/foreground.py',
        'ml/agrivision_ml/teacher_features.py', 'ml/agrivision_ml/preprocessing/images.py',
        'scripts/audit_training_overlap.py', 'scripts/Invoke-BoundedWorker.ps1')


def identity(root, config_path, config):
    rows_for_plan(root, config)
    if sha(confined(root, config['weights'])) != config['weights_sha256']:
        raise ValueError('Foreground graph changed')
    inputs = {}
    for relative, expected in config['audit_inputs'].items():
        actual = sha(confined(root, relative))
        if actual != expected:
            raise ValueError('Foreground parent evidence changed')
        inputs[relative] = actual
    return {'config_sha256': sha(config_path), 'code_sha256': {p: sha(root / p) for p in CODE},
            'inputs_sha256': inputs, 'manifest_sha256': config['manifest_sha256'],
            'weights_sha256': config['weights_sha256'],
            'packages': {p: version(p) for p in ('onnxruntime', 'numpy', 'Pillow')}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    current = identity(root, args.config, config)
    if not args.execute:
        print(json.dumps(current, indent=2)); return
    if args.approval is None:
        parser.error('--execute requires --approval')
    approval = json.loads(args.approval.read_text(encoding='utf-8'))
    if (not has_accepted_reviewer(approval) or approval.get('approved') is not True
            or approval.get('identity') != current):
        raise PermissionError('Exact independent foreground-cache approval required')
    output = confined(root, config['output'])
    if not output.is_relative_to(root / 'artifacts/experiments') or output.exists():
        raise FileExistsError('Use a new experiment directory')
    with zipfile.ZipFile(root / 'artifacts/history.zip') as archive:
        name = output.relative_to(root).as_posix()
        if any(n.startswith(name + '/') or n.rstrip('/') == name for n in archive.namelist()):
            raise FileExistsError('Experiment already archived')
    receipt = confined(root, config['process_receipt'])
    if receipt.exists():
        raise FileExistsError('Process receipt already exists')
    receipt.parent.mkdir(parents=True, exist_ok=True)
    write(receipt, {'worker_pid': os.getpid(), 'status': 'running'})
    output.mkdir(parents=True)
    write(output / 'identity.json', current)
    write(output / 'approval.json', approval)
    with zipfile.ZipFile(output / 'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in CODE:
            archive.writestr(name, (root / name).read_bytes())
        archive.writestr(args.config.resolve().relative_to(root).as_posix(), args.config.read_bytes())
    processor = sha(root / 'ml/agrivision_ml/foreground.py')
    reusable = {}
    for reference in config['reuse_indexes']:
        parent = json.loads(confined(root, reference['plan']).read_text(encoding='utf-8'))
        if parent['inputs']['ml/agrivision_ml/foreground.py'] != processor:
            raise ValueError('Existing pilot uses a different mask processor')
        data = json.loads(confined(root, reference['index']).read_text(encoding='utf-8'))
        for row in data['rows']:
            if row['model_sha256'] != config['weights_sha256'] or row['sha256'] in reusable:
                raise ValueError('Existing pilot mask identity conflicts')
            reusable[row['sha256']] = row
    rows = rows_for_plan(root, config)
    cache = confined(root, config['cache'])
    cache.mkdir(parents=True, exist_ok=True)
    runtime = SaliencyForeground(confined(root, config['weights']), config['weights_sha256'], threads=2)
    from scripts.audit_training_overlap import peak_resident_bytes
    started = time.monotonic()
    masks, reused = [], 0
    for row in rows:
        if (time.monotonic() - started >= config['resources']['wall_seconds']
                or peak_resident_bytes() > config['resources']['max_rss_bytes']):
            raise RuntimeError('Foreground cache resource guard exceeded')
        source = confined(confined(root, config['data_root']), row['path'])
        content = source.read_bytes()
        import hashlib
        if hashlib.sha256(content).hexdigest() != row['sha256']:
            raise ValueError('Foreground source bytes changed')
        path = cache / (row['sha256'] + '.png')
        if path.exists():
            previous = reusable.get(row['sha256'])
            if (previous is None or confined(root, previous['mask_path']) != path
                    or previous['mask_sha256'] != sha(path)):
                raise ValueError('An unreviewed or changed mask occupies the cache')
            item = {**row, **{k: previous[k] for k in ('mask_path', 'mask_sha256', 'foreground_fraction_at_half')}}
            reused += 1
        else:
            with decode_rgb(content) as image:
                mask, details = runtime.predict(image)
            with path.open('xb') as stream:
                mask.save(stream, format='PNG')
            item = {**row, 'mask_path': path.relative_to(root).as_posix(), 'mask_sha256': sha(path),
                    'foreground_fraction_at_half': details['foreground_fraction_at_half']}
        masks.append({**item, 'auto_screened_pending_human': True})
        if len(masks) % 100 == 0:
            write(output / 'progress.json', {'completed': len(masks), 'total': len(rows), 'reused': reused})
            print('masks', len(masks), '/', len(rows), flush=True)
    if peak_resident_bytes() > config['resources']['max_rss_bytes']:
        raise RuntimeError('Foreground peak memory exceeded')
    write(output / 'masks.json', {'manifest_sha256': config['manifest_sha256'], 'model_sha256': config['weights_sha256'],
          'processor_sha256': processor, 'masks': masks, 'scope': 'generic_saliency_research_only',
          'auto_screened_pending_human': True})
    write(output / 'result.json', {'counts': dict(Counter(r['split'] for r in masks)), 'masks': len(masks), 'reused': reused,
          'index_sha256': sha(output / 'masks.json'), 'wall_seconds': time.monotonic()-started,
          'peak_rss_bytes': peak_resident_bytes(), 'cuda_used': False, 'validation_rows_excluded': 0,
          'classifier_fitted': False, 'auto_screened_pending_human': True})
    write(receipt, {'worker_pid': os.getpid(), 'status': 'completed'})


if __name__ == '__main__':
    main()

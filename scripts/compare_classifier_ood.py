"""CPU-only OOD diagnostics from a frozen classifier and reviewed feature cache.

No classifier updates, known-image re-encoding, candidate promotion or threshold
selection from unknown photos. Launch execute with Invoke-BoundedWorker.ps1.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ml.agrivision_ml.review import has_accepted_reviewer
CODE = ('scripts/compare_classifier_ood.py', 'ml/agrivision_ml/review.py', 'scripts/Invoke-BoundedWorker.ps1',
        'ml/agrivision_ml/ood_comparison.py', 'ml/agrivision_ml/ood.py',
        'ml/agrivision_ml/inference.py', 'ml/agrivision_ml/organ.py',
        'ml/agrivision_ml/model.py', 'ml/agrivision_ml/__init__.py',
        'ml/agrivision_ml/preprocessing/images.py', 'ml/agrivision_ml/preprocessing/__init__.py')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def confined(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('OOD input/output escapes repository')
    return path


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def identity(root, config_path, config):
    if config['device'] != 'cpu' or config['threads'] != 2 or config['unknown_role'] != 'development_unknown':
        raise ValueError('This diagnostic is fixed CPU2 and development-unknown only')
    required = {config['manifest'], config['unknown_manifest'], config['known_predictions'],
                config['bundle'] + '/metadata.json', config['bundle'] + '/weights.pt'}
    if not required.issubset(config['inputs']) or config['inputs'][config['manifest']] != config['manifest_sha256']:
        raise ValueError('All frozen model/data inputs must have explicit hashes')
    inputs = {}
    for name, expected in config['inputs'].items():
        actual = sha(confined(root, name))
        if actual != expected:
            raise ValueError('OOD input changed: ' + name)
        inputs[name] = actual
    metadata = json.loads(confined(root, config['bundle'] + '/metadata.json').read_text(encoding='utf-8'))
    if (metadata['labels'] != config['labels'] or metadata['manifest_sha256'] != config['manifest_sha256']
            or metadata.get('temperature', 1.) != 1. or metadata.get('threshold') != config['confidence_threshold']
            or metadata.get('margin') != config['confidence_margin'] or not metadata.get('development_only')):
        raise ValueError('Frozen model/class/confidence coordinates differ')
    if metadata.get('weights_sha256') != config['inputs'][config['bundle'] + '/weights.pt']:
        raise ValueError('Metadata and classifier checkpoint identity differ')
    manifest = read_csv(confined(root, config['manifest']))
    if (any(r['split'] not in ('train', 'val') or r['label'] not in config['labels'] for r in manifest)
            or any(sum(r['split'] == split for r in manifest) != config['counts'][split] for split in ('train', 'val'))):
        raise ValueError('Known manifest must retain declared train/val roles')
    unknown = read_csv(confined(root, config['unknown_manifest']))
    if len(unknown) != config['counts']['unknown'] or not unknown:
        raise ValueError('Unknown reference count differs')
    known_hashes = {r['sha256'] for r in manifest}
    if (len({r['sha256'] for r in unknown}) != len(unknown)
            or any(r['sha256'] in known_hashes or r['role'] != 'development_unknown'
                   or not r['source_species_id'] or r['source_species_id'] == metadata['crop'] or r['training_admission'] != 'false'
                   or r['organ'] not in ('leaf', 'leaf_proxy') for r in unknown)):
        raise ValueError('Unknowns must be distinct non-crop leaf references, never training rows')
    return {'config_sha256': sha(config_path), 'code_sha256': {p: sha(root / p) for p in CODE},
            'input_sha256': inputs, 'runtime': {'python': sys.version.split()[0],
            'executable': str(Path(sys.executable).resolve()),
            'packages': {p: version(p) for p in ('numpy', 'torch', 'torchvision', 'timm', 'Pillow', 'scikit-learn', 'scipy')}}}


def known_cache(path, rows, labels):
    import numpy as np

    expected = {s + k for s in ('train', 'val') for k in ('_x', '_y', '_logits', '_sha256', '_path', '_group')}
    with np.load(path, allow_pickle=False) as values:
        if set(values.files) != expected:
            raise ValueError('Only exact train/val cached features and predictions are allowed')
        data = {name: values[name] for name in expected}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        for suffix, field in (('_sha256', 'sha256'), ('_path', 'path'), ('_group', 'group')):
            if not np.array_equal(data[split + suffix], [r[field] for r in selected]):
                raise ValueError('Known cache row identity/order differs')
        if not np.array_equal(data[split + '_y'], [labels.index(r['label']) for r in selected]):
            raise ValueError('Known cache class coordinates differ')
    return data


def final_affine_layer(classifier):
    """Use the actual final Linear input, including a Sequential head's normalization."""
    from torch import nn

    layers = [layer for layer in classifier.modules() if isinstance(layer, nn.Linear)]
    if not layers:
        raise ValueError('Classifier has no final Linear layer')
    return layers[-1]


def execute(root, config, output):
    import numpy as np
    import torch
    from ml.agrivision_ml.inference import Predictor
    from ml.agrivision_ml.model import classification_head
    from ml.agrivision_ml.ood_comparison import compare_ood

    torch.set_num_threads(config['threads'])
    torch.set_num_interop_threads(config['threads'])
    torch.set_float32_matmul_precision('highest')
    deadline = time.monotonic() + config['resources']['wall_seconds'] - 10
    rows = read_csv(confined(root, config['manifest']))
    pool = read_csv(confined(root, config['unknown_manifest']))
    data = known_cache(confined(root, config['known_predictions']), rows, config['labels'])
    predictor = Predictor(confined(root, config['bundle']), device='cpu')
    head = final_affine_layer(classification_head(predictor.model, predictor.metadata['architecture']))
    feature_layer = next(name for name, module in predictor.model.named_modules() if module is head)
    vectors, logits = [], []
    with torch.inference_mode():
        for row in pool:
            if time.monotonic() >= deadline:
                raise TimeoutError('OOD CPU diagnostic deadline exceeded')
            content = confined(root, row['path']).read_bytes()
            if hashlib.sha256(content).hexdigest() != row['sha256']:
                raise ValueError('Unknown image bytes changed')
            value, features = predictor._forward(BytesIO(content), head)
            logits.append(value.float().cpu().numpy())
            vectors.append(features)
    unknown_x, unknown_z = np.concatenate(vectors), np.concatenate(logits)
    comparison = compare_ood(data['train_x'], data['train_logits'], data['val_x'], data['val_logits'], data['val_y'],
        unknown_x, unknown_z, head.weight.detach().cpu().numpy(), head.bias.detach().cpu().numpy(),
        labels=config['labels'], knn_k=config['knn_k'], vim_principal_dim=config['vim_principal_dim'],
        coverage=config['known_coverage'], temperature=config['score_temperature'],
        confidence_threshold=config['confidence_threshold'], confidence_margin=config['confidence_margin'],
        unknown_role=config['unknown_role'])
    if time.monotonic() >= deadline:
        raise TimeoutError('OOD scoring exceeded deadline')
    values = {'unknown_x': unknown_x, 'unknown_logits': unknown_z,
              'unknown_sha256': np.array([r['sha256'] for r in pool]),
              'unknown_source': np.array([r['source_id'] for r in pool]),
              'unknown_species': np.array([r['source_species_id'] for r in pool]),
              'unknown_group': np.array([r['source_group'] for r in pool]),
              'known_sha256': data['val_sha256'], 'known_targets': data['val_y']}
    values.update({method + '_' + name: array for method, scores in comparison.scores.items() for name, array in scores.items()})
    np.savez_compressed(output / 'scores.npz', **values)
    indexes = {}
    for method, index in comparison.indexes.items():
        target = output / (method + '-index.npz'); index.save(target)
        indexes[method] = {'file': target.name, 'sha256': sha(target)}
    write_new(output / 'result.json', {'task': 'ood_diagnostic', 'crop': predictor.metadata['crop'],
        'model_bundle': config['bundle'], 'model_weights_sha256': config['inputs'][config['bundle'] + '/weights.pt'],
        'manifest_sha256': config['manifest_sha256'], 'counts': config['counts'],
        'feature_layer': feature_layer, 'methods': comparison.reports, 'indexes': indexes,
        'scores_sha256': sha(output / 'scores.npz'), 'known_images_reencoded': 0,
        'unknown_images_forwarded': len(pool), 'classifier_updates': 0, 'device': 'cpu', 'threads': 2,
        'unknown_scope': 'far_other_species_reference', 'auto_screened_pending_human': True,
        'physical_group_status': 'unknown_not_independent_plants', 'global_overlap_coverage_complete': False,
        'development_only': True, 'low_group_warning': True, 'deployment_promotion': False,
        'limitations': config['limitations']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if args.execute and args.approval is None:
        parser.error('--execute requires exact independent approval')
    output = confined(ROOT, config['output'])
    if not output.is_relative_to(ROOT / 'artifacts/experiments'):
        raise ValueError('OOD output must stay in experiments')
    if args.execute:
        relative = output.relative_to(ROOT).as_posix()
        with zipfile.ZipFile(ROOT / 'artifacts/history.zip') as archive:
            if any(n.startswith(relative + '/') or n.rstrip('/') == relative for n in archive.namelist()):
                raise FileExistsError('OOD experiment path was already archived')
        output.mkdir(parents=True, exist_ok=True)
        write_new(output / 'worker.json', {'worker_pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat()})
    current = identity(ROOT, args.config, config)
    if not args.execute:
        print(json.dumps(current, ensure_ascii=False, indent=2)); return
    approval = json.loads(args.approval.read_text(encoding='utf-8'))
    if (approval.get('decision') not in ('approved', 'conditionally_approved')
            or not has_accepted_reviewer(approval)
            or approval.get('conditions_satisfied') is not True or approval.get('identity') != current):
        raise PermissionError('Exact independent OOD execution approval required')
    write_new(output / 'identity.json', current); write_new(output / 'approval.json', approval)
    sources = dict(current['code_sha256']); sources[args.config.resolve().relative_to(ROOT).as_posix()] = current['config_sha256']
    with zipfile.ZipFile(output / 'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, expected in sources.items():
            content = (ROOT / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError('OOD source changed after approval')
            archive.writestr(name, content)
    os.environ.update({'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'})
    execute(ROOT, config, output)


if __name__ == '__main__':
    main()

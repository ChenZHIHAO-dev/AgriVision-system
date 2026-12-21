"""Approved raw final-affine features from a real cached public DINOv2-B.

No temporary model bundle or classifier predictions are created. The existing
encoder loop receives an archive-aware dataset instead of an OS-path adapter.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ml.agrivision_ml.review import has_accepted_reviewer

CODE = ('scripts/cache_public_backbone.py', 'ml/agrivision_ml/review.py', 'scripts/Invoke-BoundedWorker.ps1',
        'scripts/audit_training_overlap.py', 'ml/agrivision_ml/linear_probe.py',
        'ml/agrivision_ml/model.py', 'ml/agrivision_ml/train.py', 'ml/agrivision_ml/sampling.py',
        'ml/agrivision_ml/augmentation.py', 'ml/agrivision_ml/inference.py',
        'ml/agrivision_ml/organ.py', 'ml/agrivision_ml/leaf_gate.py',
        'ml/agrivision_ml/experiment_report.py', 'ml/agrivision_ml/gpu_queue.py',
        'ml/agrivision_ml/__init__.py', 'ml/agrivision_ml/preprocessing/__init__.py',
        'ml/agrivision_ml/preprocessing/image_sources.py', 'ml/agrivision_ml/preprocessing/images.py')
FIELDS = ('path', 'label', 'group', 'sha256', 'split', 'archive', 'member', 'crop_box')


def confined(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Public feature input escapes repository')
    return path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def row_identity(row):
    return [row.get(key, '') for key in FIELDS]


def rows_for_config(root, config):
    with confined(root, config['manifest']).open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    with confined(root, config['sources']).open(encoding='utf-8-sig', newline='') as stream:
        sources = list(csv.DictReader(stream))
    key = lambda row: tuple(row_identity(row))
    source_map = {key(row): row for row in sources}
    if len(source_map) != len(sources) or set(source_map) != {key(row) for row in rows}:
        raise ValueError('Source metadata must join every original member/ROI row exactly')
    seen, groups, archives = set(), {}, set()
    for row in rows:
        digest = row.get('sha256', '')
        if (row.get('split') not in {'train', 'val'} or row.get('label') not in config['labels']
                or not row.get('group') or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or digest in seen or not source_map[key(row)].get('source')
                or source_map[key(row)].get('role') not in {'baseline', 'field'}):
            raise ValueError('Only unique original train/val rows with exact reviewed labels and roles')
        seen.add(digest)
        for field in ('group', 'physical_component', 'role_component'):
            relation = row.get(field) or source_map[key(row)].get(field)
            if not relation:
                continue
            token = field, relation
            if token in groups and groups[token] != row['split']:
                raise ValueError('Physical/capture identities cross public feature roles')
            groups[token] = row['split']
        if row.get('archive'):
            if not row.get('member') or not confined(root, row['archive']).is_file():
                raise ValueError('Explicit existing archive/member locator required')
            archives.add(row['archive'])
        elif not confined(root, row['path']).is_file():
            raise ValueError('Original ordinary image locator is missing')
    for split in ('train', 'val'):
        selected = [row for row in rows if row['split'] == split]
        if (len(selected) != config['counts'][split]
                or {row['label'] for row in selected} != set(config['labels'])):
            raise ValueError('Public features cannot change split count or class coverage')
    if archives != set(config['archives']):
        raise ValueError('Every actual archive needs exactly one declared container identity')
    return rows


def identity(root, path, config):
    if (config.get('architecture') != 'dinov2_vitb14_reg4' or config.get('input_size') != 224
            or config.get('batch_size') != 8 or config.get('threads') != 2
            or config.get('resize') != 'letterbox' or config.get('feature_normalization') != 'raw_final_affine_input'):
        raise ValueError('Exact registered DINO-B224/letterbox/raw768/batch8/CPU2 protocol required')
    required = {config['manifest'], config['sources'], config['weights'], config['proposal']}
    if not required <= config['inputs'].keys():
        raise ValueError('Manifest/source/public checkpoint/method need explicit SHA pins')
    for name, expected in config['inputs'].items():
        if sha(confined(root, name)) != expected:
            raise ValueError('Public feature input changed: ' + name)
    rows = rows_for_config(root, config)
    if (any(type(config['resources'].get(key)) not in (int, float)
            or not math.isfinite(config['resources'][key]) or config['resources'][key] <= 0
            for key in ('seconds', 'max_rss_bytes'))
            or any(len(value) != 64 or any(c not in '0123456789abcdef' for c in value)
                   for value in config['archives'].values())):
        raise ValueError('Explicit finite extraction/RSS budgets and archive SHA256 identities required')
    process = confined(root, config['process_receipt'])
    if not process.is_relative_to(root/'docs/local') or process.suffix != '.json':
        raise ValueError('Raw extraction needs a fresh docs/local PID receipt')
    if not confined(root, config['output']).is_relative_to(root/'artifacts/experiments'):
        raise ValueError('Raw cache output must stay in an isolated experiment')
    return {'scope': 'public_dinov2_base_raw_features_no_classifier_fit', 'config_sha256': sha(path),
        'code_sha256': {name: sha(root/name) for name in CODE}, 'input_sha256': config['inputs'],
        'counts': config['counts'], 'labels': config['labels'],
        'row_identity_sha256': hashlib.sha256(json.dumps([row_identity(row) for row in rows], separators=(',', ':')).encode()).hexdigest(),
        'arrays': 'only train/val raw768 features; no random classifier logits or test arrays',
        'packages': {name: version(name) for name in ('numpy', 'torch', 'torchvision', 'timm', 'Pillow')},
        'executable': str(Path(sys.executable).resolve())}


class SourceImages:
    def __init__(self, reader, rows, labels, transform):
        self.reader, self.rows, self.labels, self.transform = reader, rows, labels, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with self.reader.image(row) as image:
            value = self.transform(image)
        return value, self.labels.index(row['label'])


def extract(root, config, current, output):
    import gc
    import numpy as np
    import torch
    from torch import nn
    from ml.agrivision_ml.gpu_queue import gpu_lease
    from ml.agrivision_ml.linear_probe import backbone_digest, backend_precision, encode, replace_head
    from ml.agrivision_ml.model import build_model, preprocessing
    from ml.agrivision_ml.preprocessing.image_sources import ImageSourceReader

    torch.set_num_threads(2)
    rows = rows_for_config(root, config)
    for name, expected in config['archives'].items():
        if sha(confined(root, name)) != expected:
            raise ValueError('Archive changed before approved raw extraction')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 2*1024**3:
        raise RuntimeError('Single GPU extraction requires2GiB free before model load')
    saved_precision = backend_precision();model = None
    try:
        with gpu_lease(root/'.cache/gpu-queue.lock', 'public-dinov2-B/raw768', timeout=1):
            try:
                torch.set_float32_matmul_precision('highest')
                torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
                torch.manual_seed(42)
                model = build_model(config['architecture'], len(config['labels']), True, input_size=224,
                                    pretrained_weights=confined(root, config['weights'])).eval()
                replace_head(model, config['architecture'], nn.Identity())
                model.requires_grad_(False).to('cuda')
                before = backbone_digest(model)
                transform = preprocessing(224, resize='letterbox')
                with ImageSourceReader(root) as reader:
                    def dataset_factory(_root, selected, labels, _size, training, **_kwargs):
                        if training:
                            raise ValueError('Raw cache has no training augmentation')
                        return SourceImages(reader, selected, labels, transform)
                    x, y = encode(model, root, rows, config['labels'], 224, device='cuda', batch_size=8,
                        dataset_factory=dataset_factory, deadline=time.monotonic()+config['resources']['seconds']-15,
                        cuda_limits=(4831838208, 5368709120, 536870912))
                if x.shape != (len(rows), 768) or backbone_digest(model) != before:
                    raise ValueError('Public raw768 shape or frozen encoder changed')
                data = {}
                for split in ('train', 'val'):
                    indices = [i for i, row in enumerate(rows) if row['split'] == split]
                    data.update({split+'_x': x[indices].astype(np.float32), split+'_y': y[indices],
                                 split+'_sha256': np.array([rows[i]['sha256'] for i in indices])})
                with (output/'features.npz').open('xb') as stream:
                    np.savez_compressed(stream, **data)
                norms = np.linalg.norm(data['train_x'], axis=1)
                write(output/'receipt.json', {'identity': current, 'features_sha256': sha(output/'features.npz'),
                    'feature_dimension': 768, 'feature_normalization': 'raw_final_affine_input',
                    'encoder_state_sha256': before, 'encoder_bitwise_unchanged': True,
                    'no_classifier_logits_or_fit': True, 'no_dummy_bundle': True, 'pretrained_source_sha256': config['inputs'][config['weights']],
                    'train_norm': {'min': float(norms.min()), 'mean': float(norms.mean()), 'max': float(norms.max())},
                    'image_copies_created': 0, 'final_rows_read': 0})
            finally:
                model = None;gc.collect();torch.cuda.empty_cache()
    finally:
        torch.set_float32_matmul_precision(saved_precision['float32_matmul_precision'])
        torch.backends.cuda.matmul.allow_tf32 = saved_precision['matmul_allow_tf32']
        torch.backends.cudnn.allow_tf32 = saved_precision['cudnn_allow_tf32']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args();path = confined(ROOT, str(args.config));config = load(path)
    if not args.execute:
        print(json.dumps(identity(ROOT, path, config), indent=2));return
    receipt = confined(ROOT, config['process_receipt']);receipt.parent.mkdir(parents=True, exist_ok=True)
    write(receipt, {'worker_pid': os.getpid(), 'status': 'preflight'})
    current = identity(ROOT, path, config);approval = load(confined(ROOT, str(args.approval))) if args.approval else {}
    if (not has_accepted_reviewer(approval) or approval.get('conditions_satisfied') is not True
            or approval.get('decision') not in {'approved', 'conditionally_approved'} or approval.get('identity') != current):
        raise PermissionError('Exact independent raw feature extraction approval required')
    output = confined(ROOT, config['output'])
    if output.exists():
        raise FileExistsError('No raw cache overwrite')
    with zipfile.ZipFile(ROOT/'artifacts/history.zip') as history:
        relative = output.relative_to(ROOT).as_posix()
        if any(name.rstrip('/') == relative or name.startswith(relative+'/') for name in history.namelist()):
            raise FileExistsError('Archived raw cache name already used')
    output.mkdir(parents=True);write(output/'identity.json', current);write(output/'approval.json', approval)
    with zipfile.ZipFile(output/'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, expected in {**current['code_sha256'], path.relative_to(ROOT).as_posix():current['config_sha256']}.items():
            content = (ROOT/name).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError('Raw feature source drifted after approval')
            archive.writestr(name, content)
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
    extract(ROOT, config, current, output)
    receipt.write_text(json.dumps({'worker_pid': os.getpid(), 'status': 'complete'})+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

"""Reviewed, sequential offline features from local large image teachers.

These are research teachers, not new API architectures. No text tower, network
download, test image, or duplicate backbone checkpoint is needed for extraction.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path

from .training_support import require_training_support
import shutil
import subprocess
import sys
import time
import warnings
import zipfile
from .review import has_accepted_reviewer

import numpy as np


CODE = ('ml/agrivision_ml/teacher_features.py', 'ml/agrivision_ml/review.py', 'ml/agrivision_ml/gpu_queue.py',
        'ml/agrivision_ml/sampling.py', 'ml/agrivision_ml/training_support.py', 'ml/agrivision_ml/preprocessing/images.py',
        'ml/agrivision_ml/preprocessing/image_sources.py')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def confined(root, path):
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError('Path escapes the declared root')
    return resolved


def rows_for_plan(root, config):
    """Reject final-test rows and ambiguous identities before opening pixels."""
    import csv

    manifest = confined(root, config['manifest'])
    if sha(manifest) != config['manifest_sha256']:
        raise ValueError('Manifest changed')
    with manifest.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    return checked_rows(root, config, rows)


def checked_rows(root, config, rows, planned_sources=None):
    import csv

    labels = config['labels']
    if (not isinstance(labels, list) or len(labels) < 2
            or any(not isinstance(label, str) or not label or label.strip() != label for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError('Distinct class coordinates require an ordered string list')
    identities, hashes = {}, set()
    data_root = confined(root, config['data_root'])
    for row in rows:
        if row['split'] not in ('train', 'val') or row['label'] not in labels or not row['group'].strip():
            raise ValueError('Only explicit train/val rows with reviewed groups are allowed')
        if (len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256'])
                or row['sha256'] in hashes):
            raise ValueError('Unique lowercase SHA256 per original required')
        hashes.add(row['sha256'])
        for key in (('group', row['group']), ('sha256', row['sha256'])):
            if key in identities and identities[key] != row['split']:
                raise ValueError('Group/image crosses train and val')
            identities[key] = row['split']
        resolved = (data_root / row['path']).resolve()
        if not resolved.is_relative_to(data_root):
            raise ValueError('Image path escapes declared data root')
    require_training_support(rows, labels, context='teacher checked manifest rows')
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        if set(r['label'] for r in selected) != set(labels) or len(selected) != config['counts'][split]:
            raise ValueError('Split counts or class coverage differ')
    metadata = config.get('source_metadata')
    if metadata:
        if planned_sources is None:
            path = confined(root, metadata['path'])
            if sha(path) != metadata['sha256']:
                raise ValueError('Source metadata changed')
            with path.open(encoding='utf-8-sig', newline='') as stream:
                sources = list(csv.DictReader(stream))
        else:
            sources = planned_sources
        key = lambda r: tuple(r[k] for k in ('path', 'label', 'group', 'split'))
        keyed = {key(row): row for row in sources}
        if len(keyed) != len(sources) or set(keyed) != {key(row) for row in rows}:
            raise ValueError('Source metadata must join every train/val row exactly once')
        if any(not r.get('source') or r.get('role') not in ('baseline', 'field') for r in sources):
            raise ValueError('Explicit source and baseline/field roles required')
        rows = [dict(row, source=keyed[key(row)]['source'], role=keyed[key(row)]['role']) for row in rows]
    return rows


def field_payloads(root, config):
    """Plan canonical metadata from already approved research memberships."""
    import csv
    from .preprocessing.field_manifest import compose_research_cohort, metadata_csv_bytes

    recipe = config['field_recipe']
    values = {}
    for kind in ('base_manifest', 'base_sources', 'new_train', 'external'):
        spec = recipe[kind]
        path = confined(root, spec['path'])
        if sha(path) != spec['sha256']:
            raise ValueError('Research membership parent changed: ' + kind)
        with path.open(encoding='utf-8-sig', newline='') as stream:
            values[kind] = list(csv.DictReader(stream))
    cohort = compose_research_cohort(values['base_manifest'], values['base_sources'], values['new_train'],
        values['external'], config['labels'], crop=config['crop'], base_prefix=recipe.get('base_prefix', ''))
    payloads = {kind: metadata_csv_bytes(cohort[kind]) for kind in ('manifest', 'sources', 'external')}
    expected = {'manifest': config['manifest_sha256'], 'sources': config['source_metadata']['sha256'],
                'external': config['external']['sha256']}
    if any(hashlib.sha256(payloads[k]).hexdigest() != expected[k] for k in expected):
        raise ValueError('Planned research metadata differs from exact output identity')
    checked_rows(root, config, cohort['manifest'], cohort['sources'])
    return cohort, payloads


def external_rows(root, config):
    import csv

    spec = config['external']
    path = confined(root, spec['manifest'])
    if sha(path) != spec['sha256']:
        raise ValueError('External reference manifest changed')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    known = {r['sha256'] for r in rows_for_plan(root, config)}
    if (len(rows) != spec['count'] or not rows or len({r['sha256'] for r in rows}) != len(rows)
            or any(r['split'] != 'external' or r['label'] not in config['labels'] or not r['group']
                   or r['sha256'] in known for r in rows)):
        raise ValueError('Explicit external references must stay disjoint and supported, never val')
    for row in rows:
        confined(confined(root, config['data_root']), row['path'])
    return rows


def unknown_rows(root, config):
    import csv

    spec = config['unknown_reference']
    path = confined(root, spec['manifest'])
    if sha(path) != spec['sha256']:
        raise ValueError('Far-unknown reference manifest changed')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    known = {r['sha256'] for r in rows_for_plan(root, config)}
    if (len(rows) != spec['count'] or not rows or len({r['sha256'] for r in rows}) != len(rows)
            or any(r['role'] != 'development_unknown' or r['sha256'] in known
                   or not r.get('source_species_id') or r['source_species_id'] == config['crop']
                   or r['organ'] not in ('leaf', 'leaf_proxy') or r['training_admission'] != 'false' for r in rows)):
        raise ValueError('Unknown references must remain non-crop development leaves, never training targets')
    return rows


def identity(root, config_path, config, phase):
    if phase == 'prepare' and config.get('field_recipe'):
        field_payloads(root, config)
    elif phase == 'prepare':
        pending = config.get('prepare_inputs')
        if not pending or set(pending) != {'manifest', 'sources'} or not config.get('source_metadata'):
            raise ValueError('Preparation only copies explicitly pinned manifest and source metadata')
        temporary = dict(config, manifest=pending['manifest']['path'], source_metadata=pending['sources'])
        if (pending['manifest']['sha256'] != config['manifest_sha256']
                or pending['sources']['sha256'] != config['source_metadata']['sha256']):
            raise ValueError('Preparation must preserve manifest and source bytes exactly')
        rows_for_plan(root, temporary)
    else:
        rows_for_plan(root, config)
    if config.get('feature_input') and phase not in ('fit', 'score-external'):
        raise ValueError('An existing feature cache supports CPU fitting only')
    checkpoint = confined(root, config['weights'])
    if sha(checkpoint) != config['weights_sha256']:
        raise ValueError('Local teacher checkpoint changed')
    packages = ('torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'scikit-learn', 'safetensors')
    if config['teacher'] == 'bioclip2_vitl14':
        packages += ('open-clip-torch',)
    value = {'phase': phase, 'config_sha256': sha(config_path),
             'code_sha256': {p: sha(root / p) for p in CODE},
             'weights_sha256': config['weights_sha256'], 'manifest_sha256': config['manifest_sha256'],
             'runtime': {'python': sys.version.split()[0], 'executable': str(Path(sys.executable).resolve()),
                         'packages': {p: version(p) for p in packages}}}
    if config.get('source_metadata'):
        value['source_metadata_sha256'] = config['source_metadata']['sha256']
    if config.get('sampling') == 'class-role-group':
        helper = 'scripts/maize_field_development.py'
        value['code_sha256'][helper] = sha(root / helper)
    if config.get('field_recipe'):
        for name in ('field_manifest.py', 'groups.py', 'tables.py', '__init__.py'):
            relative = 'ml/agrivision_ml/preprocessing/' + name
            value['code_sha256'][relative] = sha(root / relative)
        value['field_recipe_input_sha256'] = {k: sha(confined(root, spec['path']))
            for k, spec in config['field_recipe'].items() if isinstance(spec, dict) and 'path' in spec}
    if phase == 'prepare' and not config.get('field_recipe'):
        value['preparation_inputs_sha256'] = {kind: sha(confined(root, spec['path']))
                                             for kind, spec in config['prepare_inputs'].items()}
    if config.get('model_config'):
        value['model_config_sha256'] = sha(confined(root, config['model_config']))
    if config.get('foreground'):
        foreground = config['foreground']
        actual = sha(confined(root, foreground['index']))
        if actual != foreground['index_sha256']:
            raise ValueError('Foreground mask index changed')
        value['foreground_index_sha256'] = actual
        value['code_sha256']['ml/agrivision_ml/foreground.py'] = sha(root / 'ml/agrivision_ml/foreground.py')
    if config.get('audit_inputs'):
        value['audit_input_sha256'] = {}
        for relative, expected in config['audit_inputs'].items():
            actual = sha(confined(root, relative))
            if actual != expected:
                raise ValueError('Parent feature evidence changed')
            value['audit_input_sha256'][relative] = actual
    base = confined(root, config['output'])
    if phase in ('extract', 'external', 'unknown'):
        profile = confined(root, config['profile_reference']) if config.get('profile_reference') else base / 'profile/result.json'
        value['profile_sha256'] = sha(profile)
    if phase == 'external':
        external_rows(root, config)
        value['external_manifest_sha256'] = config['external']['sha256']
    if phase == 'unknown':
        unknown_rows(root, config)
        value['unknown_manifest_sha256'] = config['unknown_reference']['sha256']
    if config.get('feature_parent'):
        if phase != 'prepare':
            parent_features(root, config)
        else:
            for kind in ('features', 'manifest', 'snapshot'):
                spec = config['feature_parent'][kind]
                if sha(confined(root, spec['path'])) != spec['sha256']:
                    raise ValueError('Preparation parent cache changed')
        value['parent_features_sha256'] = config['feature_parent']['features']['sha256']
    if phase in ('fit', 'score-external'):
        if config.get('feature_input'):
            source = config['feature_input']
            actual = sha(confined(root, source['path']))
            if actual != source['sha256']:
                raise ValueError('Existing feature cache changed')
            value['features_sha256'] = actual
            if source.get('secondary'):
                secondary = source['secondary']
                actual = sha(confined(root, secondary['path']))
                if actual != secondary['sha256']:
                    raise ValueError('Secondary feature cache changed')
                value['secondary_features_sha256'] = actual
        else:
            value['features_sha256'] = sha(base / 'extract/features.npz')
            value['feature_result_sha256'] = sha(base / 'extract/result.json')
    if phase == 'score-external':
        external_rows(root, config)
        value['external_score_inputs_sha256'] = {}
        for kind, spec in config['external_score'].items():
            if not isinstance(spec, dict) or 'path' not in spec:
                continue
            actual = sha(confined(root, spec['path']))
            if actual != spec['sha256']:
                raise ValueError('Frozen external scoring input changed: ' + kind)
            value['external_score_inputs_sha256'][kind] = actual
    return value


def require_approval(receipt, expected):
    if (receipt.get('decision') not in ('approved', 'conditionally_approved')
            or not has_accepted_reviewer(receipt)
            or receipt.get('conditions_satisfied') is not True or receipt.get('identity') != expected):
        raise PermissionError('Exact independent method approval required')


def prepare(root, config, output):
    """Promote approved metadata bytes to a canonical data directory, no images."""
    if config.get('field_recipe'):
        cohort, payloads = field_payloads(root, config)
        targets = {'manifest': config['manifest'], 'sources': config['source_metadata']['path'],
                   'external': config['external']['manifest']}
        for kind, relative in targets.items():
            target = confined(root, relative)
            if not target.is_relative_to(root / 'data'):
                raise ValueError('Canonical research metadata belongs under data/')
            if target.exists() and target.read_bytes() != payloads[kind]:
                raise FileExistsError('Research metadata already has a different identity')
        for kind, relative in targets.items():
            target = confined(root, relative)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(payloads[kind])
        rows_for_plan(root, config); external_rows(root, config)
        write(output / 'result.json', {'status': 'prepared_research_proxy_metadata_only',
            'files': {k: {'path': p, 'sha256': sha(confined(root, p))} for k, p in targets.items()},
            **cohort['report'], 'features_or_fit_executed': False, 'development_only': True})
        return
    targets = {'manifest': config['manifest'], 'sources': config['source_metadata']['path']}
    records, payloads = {}, {}
    for kind, relative in targets.items():
        source = config['prepare_inputs'][kind]
        content = confined(root, source['path']).read_bytes()
        if hashlib.sha256(content).hexdigest() != source['sha256']:
            raise ValueError('Preparation source changed')
        target = confined(root, relative)
        if not target.is_relative_to(root / 'data'):
            raise ValueError('Canonical metadata belongs under data/')
        if target.exists() and sha(target) != source['sha256']:
            raise FileExistsError('Canonical metadata already has a different identity')
        payloads[kind] = content
        records[kind] = {'path': relative, 'sha256': source['sha256'], 'source': source['path'],
                         'action': 'reuse_identical' if target.exists() else 'copy_metadata_bytes'}
    for kind, relative in targets.items():
        target = confined(root, relative)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(payloads[kind])
        if sha(target) != records[kind]['sha256']:
            raise ValueError('Prepared metadata failed byte verification')
    rows = rows_for_plan(root, config)
    write(output / 'result.json', {'status': 'prepared_metadata_only', 'files': records,
          'counts': dict(Counter(r['split'] for r in rows)), 'images_copied': 0,
          'split_roles_changed': False, 'development_only': True,
          'final_test_evaluated': False})


def transform_for(config):
    from PIL import ImageOps
    from torchvision import transforms

    size = config['input_size']
    if config['preprocessing'] == 'imagenet_letterbox':
        geometry = transforms.Lambda(lambda image: ImageOps.pad(image, (size, size), color=(124, 116, 104)))
        mean, std = [.485, .456, .406], [.229, .224, .225]
        steps = [geometry]
    elif config['preprocessing'] == 'clip_shortest_center':
        steps = [transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(size)]
        mean, std = [.48145466, .4578275, .40821073], [.26862954, .26130258, .27577711]
    else:
        raise ValueError('Unknown teacher preprocessing')
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(mean, std)])


def build_teacher(root, config):
    """Only official local tensor files are loaded; no remote-code path exists."""
    import torch

    if config['teacher'] == 'dinov2_vitl14_reg4':
        from timm import create_model
        model = create_model('vit_large_patch14_reg4_dinov2.lvd142m', pretrained=True,
                             num_classes=0, img_size=config['input_size'],
                             pretrained_cfg_overlay={'file': str(confined(root, config['weights'])), 'hf_hub_id': None})
    elif config['teacher'] == 'bioclip2_vitl14':
        from open_clip.model import _build_vision_tower
        from safetensors import safe_open

        model_cfg = json.loads(confined(root, config['model_config']).read_text(encoding='utf-8'))['model_cfg']
        if model_cfg['vision_cfg']['image_size'] != config['input_size']:
            raise ValueError('BioCLIP input size differs from pinned official config')
        model = _build_vision_tower(model_cfg['embed_dim'], model_cfg['vision_cfg'], quick_gelu=False)
        with safe_open(confined(root, config['weights']), framework='pt', device='cpu') as source:
            visual = {k.removeprefix('visual.'): source.get_tensor(k) for k in source.keys() if k.startswith('visual.')}
        model.load_state_dict(visual, strict=True)
        del visual
    else:
        raise ValueError('Unsupported offline teacher')
    model.eval().requires_grad_(False)
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError('Teacher must remain frozen')
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise ValueError('Teacher contains nonfinite parameters')
    return model


def memory_check(torch, config):
    resources = config['resources']
    allocated, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
    free = torch.cuda.mem_get_info()[0]
    value = {'peak_allocated_bytes': allocated, 'peak_reserved_bytes': reserved, 'free_bytes': free}
    if (allocated > resources['max_allocated_bytes'] or reserved > resources['max_reserved_bytes']
            or free < resources['min_free_bytes']):
        raise RuntimeError('Teacher GPU memory guard exceeded: ' + json.dumps(value))
    return value


def extract(root, config, phase, output, deadline):
    rows = rows_for_plan(root, config)
    if phase in {"extract", "profile"}:
        require_training_support(rows, config["labels"], context="teacher after source filtering")
    import torch
    from .preprocessing.images import decode_rgb
    from .preprocessing.image_sources import ImageSourceReader

    torch.set_num_threads(config['threads'])
    torch.manual_seed(config['seed'])
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Reviewed local extraction requires CUDA BF16 support')
    torch.cuda.reset_peak_memory_stats()
    if torch.cuda.mem_get_info()[0] < config['resources']['min_start_free_bytes']:
        raise RuntimeError('Insufficient free GPU memory before teacher load')
    model = build_teacher(root, config).to('cuda')
    report = {'teacher': config['teacher'], 'parameters': sum(p.numel() for p in model.parameters()),
              'precision': 'fp32 frozen parameters + BF16 autocast', 'text_tower_instantiated': False,
              'preprocessing': config['preprocessing'], 'input_size': config['input_size'],
              'development_only': True, 'final_test_evaluated': False}
    transform = transform_for(config)
    features = {}
    data_root = confined(root, config['data_root'])
    parent_data, parent_rows = parent_features(root, config) if phase == 'extract' and config.get('feature_parent') else ({}, [])
    report['parent_images_reused'] = len(parent_rows)
    report['new_images_forwarded'] = 0
    foreground_rows = None
    if config.get('foreground'):
        settings = config['foreground']
        index = json.loads(confined(root, settings['index']).read_text(encoding='utf-8'))
        if (index['manifest_sha256'] != config['manifest_sha256']
                or index['model_sha256'] != settings['model_sha256']
                or index['processor_sha256'] != sha(root / 'ml/agrivision_ml/foreground.py')):
            raise ValueError('Foreground index is bound to a different source or processor')
        foreground_rows = {r['sha256']: r for r in index['masks']}
        if len(foreground_rows) != len(rows) or set(foreground_rows) != {r['sha256'] for r in rows}:
            raise ValueError('Every image needs exactly one pinned mask')
        report['view'] = 'foreground_soft_mask_neutral_background'
        report['foreground_index_sha256'] = settings['index_sha256']
    if phase == 'profile':
        batches = [('synthetic_profile', [None] * config['batch_size'])]
    elif phase == 'external':
        batches = [('external', external_rows(root, config))]
    elif phase == 'unknown':
        batches = [('unknown', unknown_rows(root, config))]
    else:
        batches = [(split, [r for r in rows if r['split'] == split]) for split in ('train', 'val')]
    with ImageSourceReader(data_root) as image_reader, torch.inference_mode():
        for split, selected in batches:
            complete_selected = selected
            old = parent_data.get(split + '_x')
            if old is not None:
                selected = selected[len(old):]
            vectors = []
            for start in range(0, len(selected), config['batch_size']):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Teacher extraction deadline exceeded')
                part = selected[start:start + config['batch_size']]
                if phase == 'profile':
                    images = torch.linspace(-1, 1, len(part) * 3 * config['input_size'] ** 2).reshape(
                        len(part), 3, config['input_size'], config['input_size'])
                else:
                    values = []
                    for row in part:
                        if row.get('archive') or row.get('crop_box'):
                            image = image_reader.image(row)
                        else:
                            path = (data_root / row['path']).resolve()
                            if not path.is_relative_to(data_root):
                                raise ValueError('Image path escapes data root')
                            content = path.read_bytes()
                            if hashlib.sha256(content).hexdigest() != row['sha256']:
                                raise ValueError('Image bytes changed since admission')
                            image = decode_rgb(content)
                        with image:
                            if foreground_rows is not None:
                                from PIL import Image
                                from .foreground import composite
                                mask_row = foreground_rows[row['sha256']]
                                mask_path = confined(root, mask_row['mask_path'])
                                if sha(mask_path) != mask_row['mask_sha256']:
                                    raise ValueError('Foreground mask changed')
                                with Image.open(mask_path) as mask:
                                    values.append(transform(composite(image, mask)))
                            else:
                                values.append(transform(image))
                    images = torch.stack(values)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    encoded = model(images.to('cuda'))
                vectors.append(encoded.float().cpu().numpy().copy())
                if phase != 'profile':
                    report['new_images_forwarded'] += len(part)
                del encoded, images
                report['gpu'] = memory_check(torch, config)
            if vectors:
                array = np.concatenate(vectors)
                if array.ndim != 2 or not np.isfinite(array).all():
                    raise ValueError('Nonfinite or invalid teacher features')
                norms = np.linalg.norm(array, axis=1, keepdims=True)
                if (norms <= 0).any():
                    raise ValueError('Zero teacher feature')
                array = array / norms
                if old is not None:
                    array = np.concatenate([old, array])
            elif old is not None:
                array = old.copy()
            else:
                raise ValueError('No features available for this role')
            if old is not None and not np.array_equal(array[:len(old)], old):
                raise ValueError('Parent features must remain bitwise identical')
            if phase == 'profile':
                report['feature_shape'] = list(array.shape)
            else:
                features.update({split + '_x': array, split + '_y': np.full(len(complete_selected), -1, dtype=np.int64)
                                 if split == 'unknown' else np.array([config['labels'].index(r['label']) for r in complete_selected]),
                                 split + '_sha256': np.array([r['sha256'] for r in complete_selected])})
                print(json.dumps({'split': split, 'shape': array.shape}), flush=True)
    if features:
        np.savez_compressed(output / 'features.npz', **features)
        report['features_sha256'] = sha(output / 'features.npz')
        report['counts'] = {s: len(features[s + '_y']) for s, _ in batches}
    write(output / 'result.json', report)


def feature_inputs(path, rows, labels, *, ladder_metadata=False, normalize_l2=False):
    with np.load(path, allow_pickle=False) as source:
        allowed = {split + suffix for split in ('train', 'val') for suffix in ('_x', '_y', '_sha256')}
        extra = {split + suffix for split in ('train', 'val') for suffix in ('_logits', '_path', '_group')}
        if set(source.files) != (allowed | extra if ladder_metadata else allowed):
            raise ValueError('Feature cache must contain exactly train/val fields')
        values = {k: source[k] for k in allowed}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        x, y, hashes = (values[split + suffix] for suffix in ('_x', '_y', '_sha256'))
        if (x.ndim != 2 or x.shape[1] < 1 or len(x) != len(selected) or not np.isfinite(x).all()
                or y.dtype.kind not in 'iu' or not np.array_equal(y, [labels.index(r['label']) for r in selected])
                or hashes.tolist() != [r['sha256'] for r in selected]):
            raise ValueError('Feature cache class, row or image identity differs')
    if values['train_x'].shape[1] != values['val_x'].shape[1]:
        raise ValueError('Train and val feature coordinates differ')
    if normalize_l2:
        for split in ('train', 'val'):
            array = values[split + '_x'].astype(np.float32)
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            if (norms <= 0).any() or not np.isfinite(norms).all():
                raise ValueError('L2 normalization needs finite nonzero features')
            values[split + '_x'] = array / norms
    return values


def parent_features(root, config):
    """Reuse only immutable, encoder-compatible parent rows in their exact order."""
    spec = config['feature_parent']
    for kind in ('features', 'manifest', 'snapshot'):
        if sha(confined(root, spec[kind]['path'])) != spec[kind]['sha256']:
            raise ValueError('Parent cache identity changed: ' + kind)
    with zipfile.ZipFile(confined(root, spec['snapshot']['path'])) as archive:
        original = json.loads(archive.read(spec['config_member']).decode('utf-8'))
    coordinates = ('teacher', 'crop', 'labels', 'weights_sha256', 'input_size', 'preprocessing', 'feature_normalization', 'foreground')
    if any(original.get(k) != config.get(k) for k in coordinates):
        raise ValueError('Parent features use different encoder coordinates or preprocessing')
    if (original['manifest'] != spec['manifest']['path']
            or original['manifest_sha256'] != spec['manifest']['sha256']):
        raise ValueError('Parent snapshot and manifest disagree')
    old_rows = rows_for_plan(root, original)
    rows = rows_for_plan(root, config)
    for split in ('train', 'val'):
        previous = [r for r in old_rows if r['split'] == split]
        current = [r for r in rows if r['split'] == split]
        fields = ('path', 'label', 'group', 'sha256', 'split', 'archive', 'member', 'crop_box')
        if (len(current) < len(previous) or (split == 'val' and len(current) != len(previous))
                or [tuple(r.get(k, '') for k in fields) for r in current[:len(previous)]]
                != [tuple(r.get(k, '') for k in fields) for r in previous]):
            raise ValueError('Incremental features may only append train rows; old roles/order stay fixed')
    return feature_inputs(confined(root, spec['features']['path']), old_rows, config['labels']), old_rows


def sample_weights(config, rows, labels):
    """Reuse reviewed source-role balancing instead of diluting field groups."""
    from .sampling import sampling_plan

    train = [r for r in rows if r['split'] == 'train']
    mode = config.get('sampling', 'class-group')
    if config.get('field_source_mass') is not None and mode != 'class-role-source-group':
        raise ValueError('Fixed field source masses require explicit source-role mode')
    if mode == 'class-group':
        if config.get('group_damping') is not None:
            raise ValueError('Group damping needs explicit class/role sampling cells')
        return sampling_plan(train, labels, mode, class_weight_power=0.)
    if mode not in ('class-role-group', 'class-available-role-group', 'class-role-source-group') or not config.get('source_metadata'):
        raise ValueError('Reviewed source metadata is required for class-role-group weights')
    if mode == 'class-role-group':
        from scripts.maize_field_development import join_and_weights
        _, ordered_train, weights = join_and_weights(rows, rows, labels)
        if ordered_train != train:
            raise ValueError('Source weighting changed train row order')
    else:
        roles = {label: {r['role'] for r in train if r['label'] == label} for label in labels}
        if any(not values or 'baseline' not in values for values in roles.values()):
            raise ValueError('Every available-role class must retain baseline training examples')
        if mode == 'class-role-source-group' and not config.get('allow_missing_role_cells', False) and any(len(r) != 2 for r in roles.values()):
            raise ValueError('Missing source-role cells require explicit permission')
        maximum = config.get('field_mass_max', .5)
        reference = config.get('field_mass_reference_count')
        if (isinstance(maximum, bool) or not np.isfinite(maximum) or not 0 <= maximum <= .5
                or (reference is not None and (isinstance(reference, bool) or not np.isfinite(reference) or reference <= 0))):
            raise ValueError('Invalid fixed field-mass policy')
        field_mass = {label: min(maximum, sum(r['label'] == label and r['role'] == 'field' for r in train) / reference)
                      if reference is not None else (maximum if 'field' in roles[label] else 0.) for label in labels}
        role_mass = {(label, role): field_mass[label] if role == 'field' else 1. - field_mass[label]
                     for label in labels for role in roles[label]}
        token = lambda r: r['source'] if mode == 'class-role-source-group' else 'all_sources'
        sources = {(label, role): {token(r) for r in train if r['label'] == label and r['role'] == role}
                   for label in labels for role in roles[label]}
        groups = {(label, role, source): {r['group'] for r in train if r['label'] == label and r['role'] == role and token(r) == source}
                  for (label, role), values in sources.items() for source in values}
        counts = Counter((r['label'], r['role'], token(r), r['group']) for r in train)
        weights = [role_mass[r['label'], r['role']] / (len(labels) * len(sources[r['label'], r['role']])
            * len(groups[r['label'], r['role'], token(r)]) * counts[r['label'], r['role'], token(r), r['group']]) for r in train]
    fixed_sources = config.get('field_source_mass')
    if fixed_sources is not None:
        if mode != 'class-role-source-group' or not isinstance(fixed_sources, dict):
            raise ValueError('Fixed field source masses require explicit source-role mode')
        field_labels = {label for label in labels if 'field' in roles[label]}
        if set(fixed_sources) != field_labels:
            raise ValueError('Fixed field source masses must cover exactly the available field classes')
        for label, masses in fixed_sources.items():
            if (not isinstance(masses, dict) or set(masses) != sources[label, 'field']
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or v <= 0
                           for v in masses.values())
                    or not np.isclose(sum(masses.values()), 1., atol=1e-10, rtol=0.)):
                raise ValueError('Fixed field source masses need all sources, positive finite values and sum one')
        weights = [w * len(sources[r['label'], 'field']) * fixed_sources[r['label']][r['source']]
                   if r['role'] == 'field' else w for r, w in zip(train, weights)]
    damping = config.get('group_damping')
    damping_report = None
    if damping is not None:
        from .sampling import damp_group_weights

        if (mode not in ('class-role-group', 'class-available-role-group', 'class-role-source-group') or not isinstance(damping, dict)
                or set(damping) != {'power', 'max_ratio'}):
            raise ValueError('Explicit group damping requires role cells and both parameters')
        weights, damping_report = damp_group_weights(train, weights,
            power=damping['power'], max_ratio=damping['max_ratio'],
            cell_fields=('label', 'role', 'source') if mode == 'class-role-source-group' else ('label', 'role'))
    _, plan = sampling_plan(train, labels, 'class-group', class_weight_power=0.)
    total = sum(weights)
    plan.update({'mode': mode, 'replacement': False, 'draws_per_epoch': None,
                 'rule': 'Equal class mass, then equal baseline/field role mass, then equal declared groups and rows within groups.',
                 'expected_role_probability': {role: sum(w for r, w in zip(train, weights) if r['role'] == role) / total
                                               for role in ('baseline', 'field')},
                 'expected_source_probability': {source: sum(w for r, w in zip(train, weights) if r['source'] == source) / total
                                                 for source in sorted({r['source'] for r in train})},
                 'missing_role_cells': [{'label': label, 'role': role} for label in labels for role in ('baseline', 'field')
                                        if not any(r['label'] == label and r['role'] == role for r in train)],
                 'scope': 'Analytic train-only sample weights; no replacement sampling or inverse-frequency loss. Missing cells require the explicitly selected available-role mode.'})
    if mode == 'class-available-role-group':
        plan['rule'] = 'Equal class mass, then equal available baseline/field roles per class, then declared group and row. Missing field cells stay explicit.'
    if mode != 'class-role-group':
        plan.update(field_mass_max=maximum, field_mass_reference_count=reference, per_class_field_mass=field_mass,
                    effective_nonzero_fit_rows=sum(w > 0 for w in weights))
    if mode == 'class-role-source-group':
        plan['rule'] = 'Equal class mass, declared role mass, equal sources within each role, then source-specific conservative groups and rows.'
        if fixed_sources is not None:
            plan.update(field_source_mass=fixed_sources,
                rule='Equal class mass, declared role mass, fixed field-source masses, baseline sources uniform, then source groups and rows.')
    if damping_report is not None:
        plan['group_damping'] = damping_report
        plan['rule'] += ' Explicit damping preserves each declared cell mass and caps its per-row group ratio.'
    return weights, plan


def validation_metrics(rows, targets, predicted, labels):
    """Report sources separately and keep missing classes explicit."""
    from sklearn.metrics import confusion_matrix, f1_score, recall_score

    targets, predicted = np.asarray(targets), np.asarray(predicted)
    if (not rows or any(r.get('split') != 'val' for r in rows) or len(rows) != len(targets)
            or targets.shape != predicted.shape or targets.ndim != 1
            or targets.dtype.kind not in 'iu' or predicted.dtype.kind not in 'iu'
            or (targets < 0).any() or (targets >= len(labels)).any()
            or (predicted < 0).any() or (predicted >= len(labels)).any()):
        raise ValueError('Validation identities and predictions do not align')
    classes = np.arange(len(labels))

    def one(mask):
        truth, guess = targets[mask], predicted[mask]
        counts = np.bincount(truth, minlength=len(labels))
        observed = np.flatnonzero(counts)
        return {'accuracy': float(np.mean(guess == truth)),
                'macro_f1': float(f1_score(truth, guess, labels=classes, average='macro', zero_division=0)),
                'observed_class_macro_f1': float(f1_score(truth, guess, labels=observed, average='macro', zero_division=0)),
                'recall': recall_score(truth, guess, labels=classes, average=None, zero_division=0).tolist(),
                'support': counts.tolist(), 'missing_labels': [labels[i] for i in classes[counts == 0]],
                'confusion_matrix': confusion_matrix(truth, guess, labels=classes).tolist()}

    result = one(np.ones(len(rows), dtype=bool))
    if rows and all(r.get('source') for r in rows):
        result['per_source'] = {source: one(np.array([r['source'] == source for r in rows]))
                                for source in sorted({r['source'] for r in rows})}
    if rows and all(r.get('role') in ('baseline', 'field') for r in rows):
        result['per_role'] = {role: one(np.array([r['role'] == role for r in rows]))
                              for role in sorted({r['role'] for r in rows})}
    return result


def selection_score(config, report):
    metric = config.get('selection_metric', 'macro_f1')
    if metric == 'macro_f1':
        return report['macro_f1']
    if metric in ('field_macro_f1', 'field_supported_macro_f1'):
        field = report.get('per_role', {}).get('field')
        if field is None:
            raise ValueError('Field selection needs explicit field validation')
        if metric == 'field_macro_f1':
            if field['missing_labels']:
                raise ValueError('Field selection needs every configured class in explicit field validation')
            score = field['macro_f1']
        else:
            declared, labels = config.get('selection_field_labels'), config.get('labels', [])
            if (not isinstance(declared, list) or len(declared) < 2 or len(set(declared)) != len(declared)
                    or not set(declared).issubset(labels)
                    or set(declared).intersection(field['missing_labels'])):
                raise ValueError('Partial field selection requires predeclared supported class coordinates')
            matrix = np.asarray(field['confusion_matrix'], dtype=np.float64)
            if matrix.shape != (len(labels), len(labels)):
                raise ValueError('Partial field coordinates differ from full classifier output')
            tp = np.diag(matrix)
            denominator = matrix.sum(0) + matrix.sum(1)
            f1 = np.divide(2 * tp, denominator, out=np.zeros_like(tp), where=denominator != 0)
            score = float(np.mean(f1[[labels.index(label) for label in declared]]))
        floors = config.get('source_f1_floors', {})
        if (not isinstance(floors, dict) or any(not isinstance(v, (int, float))
                or isinstance(v, bool) or not np.isfinite(v) or not 0 <= v <= 1 for v in floors.values())):
            raise ValueError('Source retention floors must be finite fractions')
        if not set(floors).issubset(report.get('per_source', {})):
            raise ValueError('Every retention source must have a reported validation cohort')
        if any(report['per_source'][source]['macro_f1'] < floor for source, floor in floors.items()):
            return -1.
        # A historical validation cohort can span multiple real sources.
        # Retain that cohort without rewriting its source identities.
        for key, metric_name in (('role_f1_floors', 'macro_f1'), ('role_accuracy_floors', 'accuracy')):
            required = config.get(key, {})
            if (not isinstance(required, dict) or any(isinstance(v, bool)
                    or not isinstance(v, (int, float)) or not np.isfinite(v) or not 0 <= v <= 1
                    for v in required.values())):
                raise ValueError('Role retention floors must be finite fractions')
            if not set(required).issubset(report.get('per_role', {})):
                raise ValueError('Every retention role must have a reported validation cohort')
            if any(report['per_role'][role][metric_name] < floor for role, floor in required.items()):
                return -1.
        recall_floors = config.get('field_recall_floors', {})
        if (not isinstance(recall_floors, dict) or not set(recall_floors).issubset(config.get('labels', []))
                or any(isinstance(v, bool) or not isinstance(v, (int, float))
                       or not np.isfinite(v) or not 0 <= v <= 1 for v in recall_floors.values())):
            raise ValueError('Field recall floors need configured labels and finite fractions')
        if set(recall_floors).intersection(field['missing_labels']):
            raise ValueError('A missing field class cannot satisfy a recall floor')
        if any(field['recall'][config['labels'].index(label)] < floor for label, floor in recall_floors.items()):
            return -1.
        return score
    if metric != 'mean_source_macro_f1':
        raise ValueError('Unsupported validation selection metric')
    sources = config.get('selection_sources')
    if not sources or len(set(sources)) != len(sources) or set(sources) != set(report.get('per_source', {})):
        raise ValueError('Source-mean selection requires the exact declared validation sources')
    if any(report['per_source'][source]['missing_labels'] for source in sources):
        raise ValueError('Incomplete source label coverage cannot silently select a full-label candidate')
    return float(np.mean([report['per_source'][source]['macro_f1'] for source in sources]))


def combine_blocks(primary, secondary, scales=None):
    blocks = [primary, secondary]
    if scales is not None:
        if len(scales) != 2 or any(isinstance(s, bool) or not np.isfinite(s) or s <= 0 for s in scales):
            raise ValueError('Both fixed teacher block weights must be finite and positive')
        norms = [np.linalg.norm(b, axis=1, keepdims=True) for b in blocks]
        if any((n <= 0).any() or not np.isfinite(n).all() for n in norms):
            raise ValueError('Teacher block normalization failed')
        blocks = [b / n * s for b, n, s in zip(blocks, norms, scales)]
    combined = np.concatenate(blocks, axis=1)
    norms = np.linalg.norm(combined, axis=1, keepdims=True)
    if (norms <= 0).any() or not np.isfinite(norms).all():
        raise ValueError('Dual feature normalization failed')
    return combined / norms


def fit(root, config, output, deadline):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    rows, labels = rows_for_plan(root, config), config['labels']
    require_training_support(rows, labels, context='teacher head final train rows')
    cached = config.get('feature_input')
    source = confined(root, cached['path']) if cached else confined(root, config['output']) / 'extract/features.npz'
    data = feature_inputs(source, rows, labels, ladder_metadata=bool(cached and cached.get('ladder_metadata')),
                          normalize_l2=bool(cached and cached.get('normalize_l2')))
    if cached and cached.get('secondary'):
        secondary = cached['secondary']
        extra = feature_inputs(confined(root, secondary['path']), rows, labels,
                               ladder_metadata=bool(secondary.get('ladder_metadata')),
                               normalize_l2=bool(secondary.get('normalize_l2')))
        for split in ('train', 'val'):
            data[split + '_x'] = combine_blocks(data[split + '_x'], extra[split + '_x'], cached.get('block_weights'))
    weights, plan = sample_weights(config, rows, labels)
    weights = np.asarray(weights) * (len(weights) / sum(weights))
    best, best_f1, candidates = None, -1., []
    for strength in config['c_values']:
        if time.monotonic() >= deadline:
            raise TimeoutError('Teacher head fitting deadline exceeded')
        head = LogisticRegression(C=strength, max_iter=2000, tol=1e-4, random_state=config['seed'])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            head.fit(data['train_x'], data['train_y'], sample_weight=weights)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        predicted = head.predict(data['val_x'])
        result = {'C': strength, 'converged': converged, 'iterations': head.n_iter_.tolist(),
                  **validation_metrics([r for r in rows if r['split'] == 'val'], data['val_y'], predicted, labels)}
        result['selection_score'] = selection_score(config, result)
        result['selection_metric'] = config.get('selection_metric', 'macro_f1')
        candidates.append(result)
        write(output / 'search.json', candidates)
        if not converged:
            raise RuntimeError('Predeclared head search requires all candidates to converge')
        if not np.isfinite(head.coef_).all() or not np.isfinite(head.intercept_).all():
            raise ValueError('Nonfinite fitted teacher head')
        if result['selection_score'] > best_f1:
            best, best_f1 = (head, result), result['selection_score']
    if best is None:
        write(output / 'result.json', {'status': 'no_eligible_candidate', 'candidates': candidates,
              'selection_metric': config.get('selection_metric', 'macro_f1'),
              'development_only': True, 'final_test_evaluated': False})
        raise RuntimeError('No teacher head meets the predeclared validation eligibility floors')
    head, result = best
    if len(labels) == 2:
        weight, bias = np.concatenate([-head.coef_ / 2, head.coef_ / 2]), np.concatenate([-head.intercept_ / 2, head.intercept_ / 2])
    else:
        weight, bias = head.coef_, head.intercept_
    for split in ('train', 'val'):
        data[split + '_logits'] = (data[split + '_x'] @ weight.T + bias).astype(np.float32)
    np.savez_compressed(output / 'head.npz', weight=weight.astype(np.float32), bias=bias.astype(np.float32))
    np.savez_compressed(output / 'predictions.npz', **data)
    write(output / 'metadata.json', {'labels': labels, 'manifest_sha256': config['manifest_sha256'],
          'teacher': config['teacher'], 'feature_normalization': 'l2_per_image', 'development_only': True,
          'preprocessing': config['preprocessing'], 'weights_sha256': config['weights_sha256'],
          'view': config.get('view', 'dual_raw_foreground' if cached and cached.get('secondary') else (
              'foreground' if config.get('foreground') else 'original')),
          'feature_block_weights': cached.get('block_weights') if cached else None})
    write(output / 'result.json', {'selected': result, 'sample_weighting': {
          **plan, 'implementation': 'analytic sample weights; no resampling', 'total_fit_mass': float(weights.sum())},
          'predictions_sha256': sha(output / 'predictions.npz'), 'head_sha256': sha(output / 'head.npz'),
          'development_only': True, 'low_group_warning': config.get('low_group_warning', True),
          'counts': dict(Counter(r['split'] for r in rows)), 'final_test_evaluated': False,
          'limitations': config['limitations']})


def external_features(path, rows, labels):
    with np.load(path, allow_pickle=False) as source:
        if set(source.files) != {'external_x', 'external_y', 'external_sha256'}:
            raise ValueError('External cache may not contain train/val aliases')
        values = {name: source[name] for name in source.files}
    x, y, hashes = (values['external_' + k] for k in ('x', 'y', 'sha256'))
    if (x.ndim != 2 or len(x) != len(rows) or not np.isfinite(x).all()
            or y.dtype.kind not in 'iu' or not np.array_equal(y, [labels.index(r['label']) for r in rows])
            or hashes.tolist() != [r['sha256'] for r in rows]):
        raise ValueError('External cache row/class coordinates differ')
    return values


def score_external(root, config, output):
    """Score a prelocked head once; external labels never pick C or a model."""
    from sklearn.metrics import confusion_matrix, f1_score, recall_score

    rows, labels = external_rows(root, config), config['labels']
    settings = config['external_score']
    data = external_features(confined(root, settings['primary']['path']), rows, labels)
    x = data['external_x']
    if settings.get('secondary'):
        extra = external_features(confined(root, settings['secondary']['path']), rows, labels)
        x = combine_blocks(x, extra['external_x'], settings.get('block_weights'))
    metadata = json.loads(confined(root, settings['metadata']['path']).read_text(encoding='utf-8'))
    if metadata['labels'] != labels or metadata['manifest_sha256'] != config['manifest_sha256']:
        raise ValueError('External head class/training coordinates differ')
    with np.load(confined(root, settings['head']['path']), allow_pickle=False) as head:
        if set(head.files) != {'weight', 'bias'}:
            raise ValueError('Frozen external head needs weight and bias only')
        weight, bias = head['weight'], head['bias']
    if weight.shape != (len(labels), x.shape[1]) or bias.shape != (len(labels),):
        raise ValueError('Frozen external head dimensions differ')
    logits, truth = x @ weight.T + bias, data['external_y']
    if not np.isfinite(logits).all():
        raise ValueError('Nonfinite external logits')
    predicted = logits.argmax(1)
    classes = np.arange(len(labels)); support = np.bincount(truth, minlength=len(labels)); observed = np.flatnonzero(support)
    np.savez_compressed(output / 'predictions.npz', external_x=x, external_logits=logits, external_y=truth,
        external_sha256=data['external_sha256'], external_path=np.array([r['path'] for r in rows]),
        external_group=np.array([r['group'] for r in rows]))
    write(output / 'result.json', {'role': 'external_research_proxy_reference', 'crop': config['crop'],
        'images': len(rows), 'accuracy': float(np.mean(predicted == truth)),
        'observed_class_macro_f1': float(f1_score(truth, predicted, labels=observed, average='macro', zero_division=0)),
        'full_label_macro_f1_zero_for_missing_not_complete_task': float(f1_score(truth, predicted, labels=classes, average='macro', zero_division=0)),
        'support': support.tolist(), 'missing_labels': [labels[i] for i in classes[support == 0]],
        'recall': recall_score(truth, predicted, labels=classes, average=None, zero_division=0).tolist(),
        'confusion_matrix': confusion_matrix(truth, predicted, labels=classes).tolist(),
        'model_selection_on_external': False, 'head_modified': False, 'development_only': True,
        'auto_screened_pending_human': True, 'low_group_warning': True, 'field_verified': False,
        'final_test_evaluated': False, 'predictions_sha256': sha(output / 'predictions.npz'),
        'limitations': config['limitations']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--phase', choices=('prepare', 'profile', 'extract', 'fit', 'external', 'score-external', 'unknown'), required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path.cwd().resolve()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    current = identity(root, args.config, config, args.phase)
    if not args.execute:
        print(json.dumps(current, indent=2)); return
    if args.approval is None:
        parser.error('--execute needs --approval')
    approval = json.loads(args.approval.read_text(encoding='utf-8'))
    require_approval(approval, current)
    if args.phase in ("extract", "profile", "fit"):
        require_training_support(rows_for_plan(root, config), config["labels"],
                                 context="approved teacher dispatch final train rows")
    output = confined(root, config['output']) / args.phase
    if args.worker:
        from .gpu_queue import gpu_lease
        context = nullcontext() if args.phase in ('prepare', 'fit', 'score-external') else gpu_lease(
            root / '.cache/gpu-queue.lock', config['teacher'] + '/' + args.phase,
            timeout=30, receipt=output / 'gpu-lease.json')
        with context:
            if args.phase == 'prepare':
                prepare(root, config, output)
            elif args.phase == 'fit':
                fit(root, config, output, args.deadline)
            elif args.phase == 'score-external':
                score_external(root, config, output)
            else:
                extract(root, config, args.phase, output, args.deadline)
        return
    if not output.is_relative_to(root / 'artifacts/experiments') or output.exists():
        raise FileExistsError('Output must be a new experiment phase')
    relative = output.relative_to(root).as_posix()
    with zipfile.ZipFile(root / 'artifacts/history.zip') as archive:
        if any(n.startswith(relative + '/') or n.rstrip('/') == relative for n in archive.namelist()):
            raise FileExistsError('Output already archived')
    if shutil.disk_usage(root).free < config['resources']['min_disk_bytes']:
        raise RuntimeError('Disk reserve too small')
    output.mkdir(parents=True)
    write(output / 'identity.json', current)
    write(output / 'approval.json', approval)
    sources = {**current['code_sha256'], args.config.resolve().relative_to(root).as_posix(): current['config_sha256']}
    key = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    snapshot = output.parent / 'source' / (key + '.zip')
    snapshot.parent.mkdir(exist_ok=True)
    if not snapshot.exists():
        with zipfile.ZipFile(snapshot, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, expected in sources.items():
                content = (root / name).read_bytes()
                if hashlib.sha256(content).hexdigest() != expected:
                    raise ValueError('Source changed after approval')
                archive.writestr(name, content)
    with zipfile.ZipFile(snapshot) as archive:
        if set(archive.namelist()) != set(sources) or any(
                hashlib.sha256(archive.read(name)).hexdigest() != expected for name, expected in sources.items()):
            raise ValueError('Shared source snapshot differs')
    write(output / 'source-snapshot.json', {'path': snapshot.relative_to(root).as_posix(), 'sha256': sha(snapshot)})
    budget = config['resources'][args.phase + '_seconds']
    started = time.monotonic()
    status, code = 'failed', None
    command = [sys.executable, '-u', '-m', 'ml.agrivision_ml.teacher_features', '--config', str(args.config.resolve()),
               '--phase', args.phase, '--execute', '--approval', str(args.approval.resolve()),
               '--worker', '--deadline', str(started + budget - 5)]
    try:
        with (output / 'execution.log').open('x', encoding='utf-8') as stream:
            code = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=budget,
                                  env={**os.environ, 'OMP_NUM_THREADS': str(config['threads']),
                                       'MKL_NUM_THREADS': str(config['threads']), 'PYTHONIOENCODING': 'utf-8'},
                                  creationflags=0x08000000 if os.name == 'nt' else 0, check=False).returncode
        status = 'completed' if code == 0 else 'failed'
        if code:
            raise RuntimeError(f'Teacher worker exited {code}; see {output}')
    except subprocess.TimeoutExpired:
        status = 'deadline_exceeded'; raise
    finally:
        write(output / 'process-receipt.json', {'status': status, 'returncode': code,
              'wall_seconds': time.monotonic() - started, 'hard_budget_seconds': budget,
              'automatic_retry': False, 'finished_utc': datetime.now(timezone.utc).isoformat()})


if __name__ == '__main__':
    main()

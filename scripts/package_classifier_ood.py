"""Reviewed archive-aware OOD export, val selection, locked final and packaging.

The existing 15-image diagnostic is unchanged. Each phase needs its own exact
independent approval. This command never activates a bundle or changes weights.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.compare_classifier_ood import confined, final_affine_layer, read_csv, sha, write_new
from ml.agrivision_ml.review import has_accepted_reviewer


PHASES = ('export-development', 'select', 'export-final', 'score-final', 'package')
ROW_FIELDS = ('path', 'label', 'group', 'sha256', 'split', 'archive', 'member', 'crop_box')
CODE = ('scripts/package_classifier_ood.py', 'ml/agrivision_ml/review.py', 'scripts/compare_classifier_ood.py',
        'scripts/Invoke-BoundedWorker.ps1', 'scripts/audit_training_overlap.py',
        'ml/agrivision_ml/ood_comparison.py', 'ml/agrivision_ml/ood.py',
        'ml/agrivision_ml/inference.py', 'ml/agrivision_ml/model.py', 'ml/agrivision_ml/organ.py', 'ml/agrivision_ml/leaf_gate.py',
        'ml/agrivision_ml/gpu_queue.py', 'ml/agrivision_ml/__init__.py',
        'ml/agrivision_ml/preprocessing/image_sources.py',
        'ml/agrivision_ml/preprocessing/images.py', 'ml/agrivision_ml/preprocessing/__init__.py')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def row_id(row):
    return json.dumps([row.get(key, '') for key in ROW_FIELDS], separators=(',', ':'))


def pool_names(config):
    if config.get('task') == 'crop_identification':
        if config.get('unknown_pools') != ['far']:
            raise ValueError('Crop OOD requires explicit unsupported-host far-only semantics')
        return ('far',)
    if config.get('unknown_pools', ['far', 'near']) != ['far', 'near']:
        raise ValueError('Disease OOD retains distinct far and same-crop near pools')
    return ('far', 'near')


def feature_roles(config, *, final=False, known_final=False):
    if final:
        return tuple('unknown_final_' + p for p in pool_names(config)) + (('known_final',) if known_final else ())
    return ('train', 'known_val') + tuple('unknown_val_' + p for p in pool_names(config))


def quality_mask(config, rows):
    import numpy as np
    policy = config.get('primary_unknown_cohort', 'all')
    if policy == 'all':
        return np.ones(len(rows), dtype=bool)
    if policy != 'curated_leaf' or not config.get('quality_curation_receipt'):
        raise ValueError('Curated leaf selection requires its pinned blind curation receipt')
    if any(r.get('gross_leaf_decision') not in {'keep_leaf', 'hold'} for r in rows):
        raise ValueError('Every unknown row needs its frozen blind quality decision')
    result = np.array([r['gross_leaf_decision'] == 'keep_leaf' for r in rows])
    if not result.any():
        raise ValueError('The fixed curated leaf cohort is empty; no replacement or fallback')
    return result


def primary_group_counts(config, grouped, prefix):
    return {prefix + '_' + p: len({row['group'] for row, keep in zip(grouped[prefix + '_' + p],
                        quality_mask(config, grouped[prefix + '_' + p])) if keep}) for p in pool_names(config)}


def known_manifest_binding(root, config, metadata):
    """Keep separate, explicitly saved train/val manifests in crop expansion."""
    parts = config.get('known_manifest_parts')
    if parts is None:
        return metadata.get('manifest_sha256') == config['inputs'][config['known_manifest']]
    if config.get('task') != 'crop_identification' or set(parts) != {'train', 'regression', 'new_val'}:
        raise ValueError('Separate known manifests are only the reviewed crop train/regression/new-val contract')
    if metadata.get('manifest_sha256') != config['inputs'].get(parts['train']):
        return False
    expected, actual = [], read_csv(confined(root, config['known_manifest']))
    for name in ('train', 'regression', 'new_val'):
        path = parts[name]
        if path not in config['inputs']:
            raise ValueError('Every known manifest part needs a direct SHA pin')
        if name != 'train':
            spec = metadata.get('validation_manifests', {}).get(name, {})
            if spec.get('path') != path or spec.get('sha256') != config['inputs'][path]:
                return False
        rows = read_csv(confined(root, path))
        if any(r['split'] != ('train' if name == 'train' else 'val') for r in rows):
            return False
        expected.extend(rows)
    return [row_id(r) for r in expected] == [row_id(r) for r in actual]


def roles(root, config):
    """Validate identities/roles only. No image decoding or OOD scoring."""
    known = read_csv(confined(root, config['known_manifest']))
    unknown_val = read_csv(confined(root, config['unknown_val_manifest']))
    final = read_csv(confined(root, config['unknown_final_manifest']))
    pools = pool_names(config)
    grouped = {name: [] for name in ('train', 'known_val',
                *(role + '_' + p for role in ('unknown_val', 'unknown_final') for p in pools))}
    for row in known:
        if row.get('split') not in {'train', 'val'} or row.get('label') not in config['labels']:
            raise ValueError('Known manifest must retain train/val classifier labels')
        grouped['train' if row['split'] == 'train' else 'known_val'].append(row)
    for rows, role, split in ((unknown_val, 'unknown_val', 'val'), (final, 'unknown_final', 'test')):
        for row in rows:
            if (row.get('role') != role or row.get('split') != split or row.get('pool') not in pools
                    or str(row.get('training_admission', '')).lower() != 'false'
                    or not row.get('source_crop') or not row.get('source_label')):
                raise ValueError('Unknown manifests need explicit far/near, role, crop, author label and non-training status')
            if config.get('task') == 'crop_identification':
                if row['source_crop'] in config['labels']:
                    raise ValueError('Crop unknown hosts must be outside the complete crop label set')
            elif (row['pool'] == 'near') != (row['source_crop'] == config['crop']):
                raise ValueError('Near means same crop; far means another crop')
            grouped[role + '_' + row['pool']].append(row)
    if config.get('primary_unknown_cohort', 'all') != 'all':
        for name, rows in grouped.items():
            if name.startswith('unknown_'):
                quality_mask(config, rows)
    if config.get('known_final_manifest'):
        grouped['known_final'] = read_csv(confined(root, config['known_final_manifest']))
        if any(r.get('split') != 'test' or r.get('label') not in config['labels'] for r in grouped['known_final']):
            raise ValueError('Known final must be fixed classifier-label test rows')
    seen_sha, seen_groups = {}, {}
    for name, rows in grouped.items():
        if not rows:
            raise ValueError('Every declared train/known/far/near role must be nonempty')
        split_role = 'train' if name == 'train' else 'test' if 'final' in name else 'val'
        for row in rows:
            sha_value, group = row.get('sha256', ''), row.get('group', '')
            if (len(sha_value) != 64 or any(c not in '0123456789abcdef' for c in sha_value)
                    or not group or not row.get('path')):
                raise ValueError('Manifest row identity is incomplete')
            if sha_value in seen_sha:
                raise ValueError('A raw image may have only one role/view across OOD manifests')
            relation_ids = {('group', group)}
            relation_ids.update((field, row[field]) for field in ('physical_component', 'role_component') if row.get(field))
            for relation in relation_ids:
                if relation in seen_groups and seen_groups[relation] != split_role:
                    raise ValueError('A physical/capture group crosses OOD roles')
                seen_groups[relation] = split_role
            seen_sha[sha_value] = name
    return grouped


def phase_dependencies(config, phase):
    required = {config['bundle'] + '/metadata.json', config['bundle'] + '/weights.pt',
                config['known_manifest'], config['unknown_val_manifest'], config['unknown_final_manifest']}
    if config.get('known_final_manifest'):
        required.add(config['known_final_manifest'])
    required.update(config.get('known_manifest_parts', {}).values())
    if config.get('primary_unknown_cohort', 'all') == 'curated_leaf':
        required.add(config['quality_curation_receipt'])
    if phase in {'select', 'score-final'}:
        required.update((config['development_cache'], config['development_cache_receipt']))
    if phase in {'export-final', 'score-final', 'package'}:
        required.add(config['selection_lock'])
    if phase == 'score-final':
        required.update((config['final_cache'], config['final_cache_receipt']))
    if phase == 'package':
        required.add(config['final_report'])
    if phase == 'export-development' and config.get('known_feature_reuse'):
        reuse = config['known_feature_reuse']
        required.update((reuse['cache'], reuse['receipt'], reuse['parent_bundle'] + '/metadata.json',
                         reuse['parent_bundle'] + '/weights.pt'))
    return required


def identity(root, config_path, config, phase):
    if (phase not in PHASES or config.get('schema_version') != 1 or config.get('threads') != 2
            or config.get('batch_size', 8) != 8 or config.get('known_coverage') != .95
            or config.get('knn_values') != [5, 10, 20, 50] or config.get('vim_principal_dim') != 512):
        raise ValueError('Explicit CPU2/batch8/coverage95/K5,10,20,50/ViM512 protocol required')
    expected_methods = {'msp', 'energy', 'vim512', 'knn5', 'knn10', 'knn20', 'knn50'}
    if (set(config.get('selection_order', [])) != expected_methods
            or len(config['selection_order']) != len(expected_methods)):
        raise ValueError('Predeclare the full deterministic selection tie order')
    resources = config.get('resources', {})
    if any(type(resources.get(name)) not in {int, float} or not math.isfinite(resources[name]) or resources[name] <= 0
           for name in ('wall_seconds', 'max_rss_bytes')):
        raise ValueError('Explicit finite positive wall-time/RSS budgets are required')
    output = confined(root, config['output'])
    receipt = confined(root, config['process_receipt'])
    if (not output.is_relative_to(root / 'artifacts/experiments')
            or not receipt.is_relative_to(root / 'docs/local') or receipt.suffix != '.json'
            or receipt.is_relative_to(output)):
        raise ValueError('A fresh experiment output and separate docs/local process receipt are required')
    inputs = {}
    for name, expected in config['inputs'].items():
        actual = sha(confined(root, name))
        if actual != expected:
            raise ValueError('OOD input changed: ' + name)
        inputs[name] = actual
    required = phase_dependencies(config, phase)
    if not required <= inputs.keys():
        raise ValueError('All phase dependencies need explicit input SHA256 pins')
    metadata = load(confined(root, config['bundle'] + '/metadata.json'))
    weights_sha = inputs[config['bundle'] + '/weights.pt']
    crop_task = config.get('task') == 'crop_identification'
    if (metadata.get('labels') != config['labels'] or metadata.get('crop') != config['crop']
            or (crop_task and metadata.get('task') != 'crop_identification')
            or metadata.get('weights_sha256') != weights_sha or not metadata.get('development_only')
            or not known_manifest_binding(root, config, metadata)
            or metadata.get('field_verified') is True or metadata.get('validated') is True):
        raise ValueError('Only the exact development candidate, label order and weights are admissible')
    grouped = roles(root, config)
    if phase.startswith('export'):
        names = feature_roles(config, final=phase == 'export-final', known_final='known_final' in grouped)
        archives = {r['archive'] for name in names for r in grouped[name] if r.get('archive')}
        if not archives <= inputs.keys():
            raise ValueError('Every actual ZIP source needs one input SHA pin, not a member OS path')
    return {'scope': 'classifier_ood_' + phase.replace('-', '_'), 'phase': phase,
            'config_sha256': sha(config_path), 'code_sha256': {name: sha(root / name) for name in CODE},
            'input_sha256': inputs, 'role_counts': {name: len(rows) for name, rows in grouped.items()},
            'role_groups': {name: len({r['group'] for r in rows}) for name, rows in grouped.items()},
            'classifier_weights_sha256': weights_sha, 'executable': str(Path(sys.executable).resolve()),
            'versions': {name: version(name) for name in ('torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'scipy')}}


def export_features(root, config, grouped, names, output, current, guard):
    """One backbone call per batch, with the exact final-affine input hook."""
    import numpy as np
    import torch
    from ml.agrivision_ml.gpu_queue import gpu_lease
    from ml.agrivision_ml.inference import Predictor
    from ml.agrivision_ml.model import classification_head
    from ml.agrivision_ml.preprocessing.image_sources import ImageSourceReader

    device = config.get('export_device', 'cuda')
    if device not in {'cpu', 'cuda'}:
        raise ValueError('An explicit export device is required')
    lease = gpu_lease(root / '.cache/gpu-queue.lock', current['scope'], timeout=1,
                      receipt=output / 'gpu-lease.json') if device == 'cuda' else nullcontext()
    with lease:
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        predictor = Predictor(confined(root, config['bundle']), device=device)
        head = final_affine_layer(classification_head(predictor.model, predictor.metadata['architecture']))
        layer_name = next(name for name, module in predictor.model.named_modules() if module is head)
        values = {'weight': head.weight.detach().float().cpu().numpy(),
                  'bias': head.bias.detach().float().cpu().numpy() if head.bias is not None else np.zeros(len(config['labels']))}
        reuse_report = None
        if config.get('known_feature_reuse') and current['phase'] == 'export-development':
            reused, reuse_report = reused_crop_features(root, config, grouped, predictor, head, values, guard)
            values.update(reused)
        with ImageSourceReader(root) as reader, torch.inference_mode():
            for name in names:
                if name + '_x' in values:
                    continue
                rows, xs, zs = grouped[name], [], []
                for start in range(0, len(rows), 8):
                    guard()
                    batch = []
                    for row in rows[start:start + 8]:
                        with reader.image(row) as image:
                            batch.append(predictor.transform(image))
                    tensor = torch.stack(batch).to(predictor.device)
                    captured = []
                    handle = head.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach()))
                    try:
                        logits = predictor.model(tensor)
                    finally:
                        handle.remove()
                    if len(captured) != 1 or captured[0].shape != (len(batch), head.in_features):
                        raise ValueError('Final-affine hook did not run exactly once per batch')
                    expected = torch.nn.functional.linear(captured[0], head.weight, head.bias)
                    if not torch.allclose(logits, expected, rtol=1e-4, atol=1e-5):
                        raise ValueError('Captured feature is not the real raw-logit affine input')
                    xs.append(captured[0].float().cpu().numpy())
                    zs.append(logits.float().cpu().numpy())
                values[name + '_x'], values[name + '_logits'] = np.concatenate(xs), np.concatenate(zs)
                values[name + '_row_id'] = np.array([row_id(row) for row in rows])
                values[name + '_y'] = np.array([config['labels'].index(r['label']) if name in {'train', 'known_val', 'known_final'}
                                                else -1 for r in rows], dtype=np.int64)
    cache = output / 'features.npz'
    with cache.open('xb') as stream:
        np.savez_compressed(stream, **values)
    write_new(output / 'cache-receipt.json', {'schema_version': 1, 'phase': current['phase'],
        'cache_sha256': sha(cache), 'identity': current, 'feature_layer': layer_name,
        'labels': config['labels'], 'source_metadata_sha256': current['input_sha256'][config['bundle'] + '/metadata.json'],
        'source_weights_sha256': current['classifier_weights_sha256'], 'roles': list(names),
        'preprocessing': 'ImageSourceReader.image(EXIF/ROI) then Predictor.transform',
        'raw_logits': True, 'forward_batch_size': 8, 'classifier_updates': 0,
        **({'known_feature_reuse': reuse_report} if reuse_report else {})})


def reused_crop_features(root, config, grouped, predictor, head, affine, guard):
    """Reuse only exact frozen-parent axes; prove tensors and real image parity."""
    import numpy as np
    import torch
    from ml.agrivision_ml.preprocessing.image_sources import ImageSourceReader

    reuse = config['known_feature_reuse']
    if (config.get('task') != 'crop_identification' or reuse.get('kind') != 'frozen_parent_crop_expansion'
            or not config.get('known_manifest_parts')):
        raise ValueError('Known feature reuse is restricted to the frozen-parent crop contract')
    parent, parts = reuse['parent_bundle'], config['known_manifest_parts']
    parent_meta = load(confined(root, parent + '/metadata.json'))
    receipt = load(confined(root, reuse['receipt']))
    proof = receipt.get('source_identity', {})
    if (predictor.metadata.get('parent_bundle') != {'path': parent,
            'weights_sha256': config['inputs'][parent + '/weights.pt'],
            'metadata_sha256': config['inputs'][parent + '/metadata.json']}
            or proof.get('parent_weights_sha256') != config['inputs'][parent + '/weights.pt']
            or proof.get('parent_metadata_sha256') != config['inputs'][parent + '/metadata.json']
            or proof.get('parent_tensors_unchanged') is not True
            or proof.get('feature_normalization') != 'raw_final_affine_input'
            or proof.get('target_labels') != config['labels']
            or receipt.get('features_sha256') != config['inputs'][reuse['cache']]
            or any(receipt.get('manifest_sha256', {}).get(k) != config['inputs'][v] for k, v in parts.items())
            or any(predictor.metadata.get(k) != parent_meta.get(k) for k in
                   ('architecture', 'input_size', 'resize', 'normalization'))):
        raise ValueError('Reused parent feature provenance or preprocessing differs')
    original = torch.load(confined(root, parent + '/weights.pt'), map_location='cpu', weights_only=True, mmap=True)
    actual = predictor.model.state_dict()
    layer = next(name for name, module in predictor.model.named_modules() if module is head)
    changed = {layer + '.weight', layer + '.bias'}
    if set(original) != set(actual) or any(not torch.equal(original[k].contiguous().view(torch.uint8),
            actual[k].detach().cpu().contiguous().view(torch.uint8)) for k in actual if k not in changed):
        raise ValueError('A reused encoder or organ tensor changed')
    with np.load(confined(root, reuse['cache']), allow_pickle=False) as arrays:
        required = {'parent_weight', 'parent_bias'} | {s + t for s in ('train', 'val')
                    for t in ('_x', '_y', '_parent_logits', '_row_id')}
        if set(arrays.files) != required:
            raise ValueError('Unexpected arrays in reused known-only feature cache')
        cached = {k: arrays[k] for k in arrays.files}
    parent_w, parent_b = cached['parent_weight'], cached['parent_bias']
    if (not np.array_equal(parent_w, original[layer + '.weight'].numpy())
            or not np.array_equal(parent_b, original[layer + '.bias'].numpy())):
        raise ValueError('Reused parent head coordinates changed')
    values = {}
    for source, target in (('train', 'train'), ('val', 'known_val')):
        guard()
        rows, x = grouped[target], cached[source + '_x']
        if (x.shape != (len(rows), head.in_features) or not np.isfinite(x).all()
                or not np.array_equal(cached[source + '_row_id'], [row_id(r) for r in rows])
                or not np.array_equal(cached[source + '_y'], [config['labels'].index(r['label']) for r in rows])
                or not np.allclose(x @ parent_w.T + parent_b, cached[source + '_parent_logits'], rtol=1e-4, atol=1e-4)):
            raise ValueError('Reused raw axes, rows, labels or parent logits differ')
        values.update({target + '_x': x, target + '_logits': x @ affine['weight'].T + affine['bias'],
                       target + '_row_id': cached[source + '_row_id'], target + '_y': cached[source + '_y']})
    indices = reuse.get('parity_train_rows')
    if (not isinstance(indices, list) or len(indices) != 8 or len(set(indices)) != 8
            or any(type(i) is not int or not 0 <= i < len(grouped['train']) for i in indices)):
        raise ValueError('Eight fixed real train parity rows required before cache reuse')
    guard()
    batch, captured = [], []
    with ImageSourceReader(root) as reader, torch.inference_mode():
        for i in indices:
            with reader.image(grouped['train'][i]) as image:
                batch.append(predictor.transform(image))
        hook = head.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach()))
        try:
            logits = predictor.model(torch.stack(batch).to(predictor.device)).float().cpu().numpy()
        finally:
            hook.remove()
    if (len(captured) != 1
            or not np.allclose(captured[0].float().cpu().numpy(), values['train_x'][indices], rtol=1e-4, atol=1e-4)
            or not np.allclose(logits, values['train_logits'][indices], rtol=1e-4, atol=1e-4)):
        raise ValueError('Real registered-model forward does not reproduce reused raw features/logits')
    return values, {'source_cache_sha256': config['inputs'][reuse['cache']],
        'source_receipt_sha256': config['inputs'][reuse['receipt']],
        'parent_weights_sha256': config['inputs'][parent + '/weights.pt'],
        'all_non_head_tensors_byte_identical': True, 'real_train_forward_rows': indices,
        'real_forward_parity_passed': True, 'known_rows_reused': len(grouped['train']) + len(grouped['known_val']),
        'unknown_or_final_features_reused': False, 'raw_axes': True}


def checked_cache(root, config, cache_key, receipt_key, grouped, expected_names):
    import numpy as np

    receipt = load(confined(root, config[receipt_key]))
    expected_phase = 'export-development' if cache_key == 'development_cache' else 'export-final'
    if (receipt.get('cache_sha256') != config['inputs'][config[cache_key]]
            or receipt.get('source_weights_sha256') != config['inputs'][config['bundle'] + '/weights.pt']
            or receipt.get('source_metadata_sha256') != config['inputs'][config['bundle'] + '/metadata.json']
            or receipt.get('labels') != config['labels'] or receipt.get('raw_logits') is not True
            or receipt.get('phase') != expected_phase
            or set(receipt.get('roles', [])) != set(expected_names)):
        raise ValueError('Feature cache receipt/model/phase identity differs')
    receipt_inputs = receipt.get('identity', {}).get('input_sha256', {})
    for key in ('known_manifest', 'unknown_val_manifest', 'unknown_final_manifest', 'known_final_manifest'):
        if config.get(key) and receipt_inputs.get(config[key]) != config['inputs'][config[key]]:
            raise ValueError('Cache manifest/lineage metadata identity differs')
    if expected_phase == 'export-final' and receipt_inputs.get(config['selection_lock']) != config['inputs'][config['selection_lock']]:
        raise ValueError('Final cache was not exported under this selection lock')
    preprocessing_code = ('scripts/package_classifier_ood.py', 'scripts/compare_classifier_ood.py',
                          'ml/agrivision_ml/model.py', 'ml/agrivision_ml/inference.py',
                          'ml/agrivision_ml/preprocessing/image_sources.py', 'ml/agrivision_ml/preprocessing/images.py')
    cached_code = receipt.get('identity', {}).get('code_sha256', {})
    if any(cached_code.get(name) != sha(root / name) for name in preprocessing_code):
        raise ValueError('Feature export code/preprocessing identity differs')
    expected = {'weight', 'bias'} | {name + suffix for name in expected_names for suffix in ('_x', '_logits', '_row_id', '_y')}
    with np.load(confined(root, config[cache_key]), allow_pickle=False) as state:
        if set(state.files) != expected:
            raise ValueError('Feature cache contains undeclared/final/alternative arrays')
        data = {name: state[name] for name in state.files}
    weight, bias = data['weight'], data['bias']
    if weight.ndim != 2 or weight.shape[0] != len(config['labels']) or bias.shape != (len(config['labels']),):
        raise ValueError('Cache final classifier shape differs')
    for name in expected_names:
        x, z, rows = data[name + '_x'], data[name + '_logits'], grouped[name]
        if (not np.array_equal(data[name + '_row_id'], [row_id(row) for row in rows])
                or x.shape != (len(rows), weight.shape[1]) or z.shape != (len(rows), len(config['labels']))
                or not np.isfinite(x).all() or not np.isfinite(z).all()
                or not np.allclose(x @ weight.T + bias, z, rtol=1e-4, atol=1e-4)):
            raise ValueError('Cache row identity/ROI or actual raw affine coordinates differ')
        expected_y = [config['labels'].index(r['label']) if name in {'train', 'known_val', 'known_final'} else -1 for r in rows]
        if not np.array_equal(data[name + '_y'], expected_y):
            raise ValueError('Cache class coordinates differ')
    return data, receipt


def selection_lock(root, config):
    lock = load(confined(root, config['selection_lock']))
    if (lock.get('schema_version') != 1 or lock.get('locked') is not True
            or lock.get('source_weights_sha256') != config['inputs'][config['bundle'] + '/weights.pt']
            or lock.get('source_metadata_sha256') != config['inputs'][config['bundle'] + '/metadata.json']
            or lock.get('labels') != config['labels'] or lock.get('final_used_for_selection') is not False
            or lock.get('known_manifest_sha256') != config['inputs'][config['known_manifest']]
            or lock.get('unknown_val_manifest_sha256') != config['inputs'][config['unknown_val_manifest']]
            or lock.get('unknown_final_manifest_sha256') != config['inputs'][config['unknown_final_manifest']]):
        raise ValueError('Selection lock is not bound to this classifier/final cohort')
    if (lock.get('unknown_pools', ['far', 'near']) != list(pool_names(config))
            or lock.get('primary_unknown_cohort', 'all') != config.get('primary_unknown_cohort', 'all')
            or (config.get('primary_unknown_cohort') == 'curated_leaf'
                and lock.get('quality_curation_receipt_sha256') != config['inputs'][config['quality_curation_receipt']])):
        raise ValueError('Locked unknown semantics or blind quality cohort changed')
    ood = lock.get('ood', {})
    threshold, temperature = ood.get('threshold'), ood.get('temperature')
    if (ood.get('schema_version') != 1 or ood.get('method') not in {'knn', 'vim', 'msp', 'energy'}
            or ood.get('calibrated') is not True or ood.get('calibration_split') != 'val'
            or ood.get('score_direction') != 'higher_is_unknown'
            or type(threshold) not in {int, float} or not math.isfinite(threshold)
            or type(temperature) not in {int, float} or not math.isfinite(temperature) or temperature <= 0
            or ood.get('model_weights_sha256') != lock['source_weights_sha256']):
        raise ValueError('Locked runtime OOD metadata is invalid or not checkpoint-bound')
    if ood['method'] in {'knn', 'vim'} and (temperature != 1. or not isinstance(ood.get('feature_layer'), str)
                                           or not ood['feature_layer']):
        raise ValueError('Feature OOD requires raw logits and the actual final affine layer')
    selected = ('knn' + str(ood.get('k')) if ood['method'] == 'knn' else
                'vim' + str(ood.get('principal_dim')) if ood['method'] == 'vim' else ood['method'])
    if selected != lock.get('selected_method') or selected not in config['selection_order']:
        raise ValueError('Locked method/hyperparameters were not in the predeclared grid')
    return lock


def load_index(root, config, lock):
    from ml.agrivision_ml.ood import KNNIndex, ViMScorer

    spec = lock.get('index')
    if lock['ood']['method'] not in {'knn', 'vim'}:
        if spec is not None:
            raise ValueError('Logit-only OOD must not attach a feature index')
        return None, None
    if not isinstance(spec, dict) or config['inputs'].get(spec['path']) != spec['sha256']:
        raise ValueError('Locked feature index requires a direct input SHA pin')
    path = confined(root, spec['path'])
    if sha(path) != spec['sha256']:
        raise ValueError('Locked OOD index bytes changed')
    scorer = KNNIndex.load(path) if lock['ood']['method'] == 'knn' else ViMScorer.load(path)
    if ((lock['ood']['method'] == 'knn' and scorer.k != lock['ood']['k'])
            or (lock['ood']['method'] == 'vim' and scorer.principal_dim != lock['ood']['principal_dim'])):
        raise ValueError('Locked OOD index hyperparameters differ')
    dimension = scorer.features.shape[1] if lock['ood']['method'] == 'knn' else len(scorer.origin)
    if dimension != lock['feature_dimension'] or (lock['ood']['method'] == 'vim' and scorer.num_classes != len(lock['labels'])):
        raise ValueError('Locked OOD index/classifier dimensions differ')
    return scorer, path


def select(root, config, grouped, output, current):
    import numpy as np
    from ml.agrivision_ml.ood_comparison import compare_ood_grid

    names = feature_roles(config)
    data, receipt = checked_cache(root, config, 'development_cache', 'development_cache_receipt', grouped, names)
    metadata = load(confined(root, config['bundle'] + '/metadata.json'))
    result = compare_ood_grid(data['train_x'], data['train_logits'], data['known_val_x'], data['known_val_logits'],
        data['known_val_y'], {name: (data['unknown_val_' + name + '_x'][quality_mask(config, grouped['unknown_val_' + name])],
                                    data['unknown_val_' + name + '_logits'][quality_mask(config, grouped['unknown_val_' + name])])
                                 for name in pool_names(config)}, data['weight'], data['bias'], labels=config['labels'],
        knn_values=tuple(config['knn_values']), vim_principal_dim=512, coverage=.95,
        temperature=config.get('score_temperature', 1.), confidence_threshold=metadata.get('threshold', .8),
        confidence_margin=metadata.get('margin', .2), confidence_temperature=metadata.get('temperature', 1.),
        selection_order=config['selection_order'], pool_names=pool_names(config))
    winner, index_spec = result.winner, None
    if winner in result.indexes:
        path = output / 'ood_index.npz'
        result.indexes[winner].save(path)
        index_spec = {'path': path.relative_to(root).as_posix(), 'sha256': sha(path)}
    method = 'knn' if winner.startswith('knn') else 'vim' if winner.startswith('vim') else winner
    ood = {'schema_version': 1, 'method': method, 'threshold': result.reports[winner]['threshold'],
           'score_direction': 'higher_is_unknown', 'calibrated': True, 'calibration_split': 'val',
           'temperature': config.get('score_temperature', 1.) if method in {'energy', 'msp'} else 1.,
           'model_weights_sha256': current['classifier_weights_sha256'], 'feature_layer': receipt['feature_layer']}
    if method == 'knn':
        ood['k'] = result.indexes[winner].k
    if method == 'vim':
        ood['principal_dim'] = result.indexes[winner].principal_dim
    lock = {'schema_version': 1, 'locked': True, 'selected_method': winner, 'ood': ood, 'index': index_spec,
            'source_weights_sha256': current['classifier_weights_sha256'],
            'source_metadata_sha256': current['input_sha256'][config['bundle'] + '/metadata.json'],
            'labels': config['labels'], 'feature_dimension': int(data['weight'].shape[1]),
            'known_manifest_sha256': current['input_sha256'][config['known_manifest']],
            'unknown_val_manifest_sha256': current['input_sha256'][config['unknown_val_manifest']],
            'unknown_final_manifest_sha256': current['input_sha256'][config['unknown_final_manifest']],
            'selection_policy': result.selection_policy, 'final_used_for_selection': False,
            'development_cache_sha256': config['inputs'][config['development_cache']], 'execution_identity': current}
    if config.get('task') == 'crop_identification' or config.get('primary_unknown_cohort') == 'curated_leaf':
        lock.update(unknown_pools=list(pool_names(config)),
                    primary_unknown_cohort=config.get('primary_unknown_cohort', 'all'))
        if config.get('primary_unknown_cohort') == 'curated_leaf':
            lock['quality_curation_receipt_sha256'] = config['inputs'][config['quality_curation_receipt']]
    write_new(output / 'selection-lock.json', lock)
    primary_groups = primary_group_counts(config, grouped, 'unknown_val')
    write_new(output / 'result.json', {'methods': result.reports, 'selected_method': winner,
        'selection_policy': result.selection_policy, 'role_groups': current['role_groups'],
        'primary_unknown_cohort': config.get('primary_unknown_cohort', 'all'),
        'primary_counts': {p: int(quality_mask(config, grouped['unknown_val_' + p]).sum()) for p in pool_names(config)},
        'primary_role_groups': primary_groups,
        'low_group_warning': any(n < 20 for n in primary_groups.values()),
        'binomial_ci_unit': 'image; correlated capture groups do not establish independent Bernoulli trials',
        'deployment_promotion': False})
    arrays = {method + '_' + key: value for method, scores in result.scores.items() for key, value in scores.items()}
    with (output / 'development-scores.npz').open('xb') as stream:
        np.savez_compressed(stream, **arrays)


def score_final(root, config, grouped, output):
    import numpy as np
    from ml.agrivision_ml.ood_comparison import score_locked_ood

    lock = selection_lock(root, config)
    scorer, _path = load_index(root, config, lock)
    lock_path = confined(root, config['selection_lock'])
    write_new(lock_path.parent / 'final-score-started.json', {'selection_lock_sha256': sha(lock_path),
                                                             'output': output.relative_to(root).as_posix()})
    dev, _ = checked_cache(root, config, 'development_cache', 'development_cache_receipt', grouped, feature_roles(config))
    final_names = feature_roles(config, final=True, known_final='known_final' in grouped)
    final, receipt = checked_cache(root, config, 'final_cache', 'final_cache_receipt', grouped, final_names)
    if not np.array_equal(dev['weight'], final['weight']) or not np.array_equal(dev['bias'], final['bias']):
        raise ValueError('Final export used a different classifier head')
    if receipt['feature_layer'] != lock['ood']['feature_layer']:
        raise ValueError('Final export feature hook differs from selection lock')
    known = 'known_final' if 'known_final' in final_names else 'known_val'
    reference = final if known == 'known_final' else dev
    report = score_locked_ood(lock['ood']['method'], lock['ood']['threshold'],
        reference[known + '_x'], reference[known + '_logits'],
        {name: (final['unknown_final_' + name + '_x'][quality_mask(config, grouped['unknown_final_' + name])],
                final['unknown_final_' + name + '_logits'][quality_mask(config, grouped['unknown_final_' + name])])
         for name in pool_names(config)}, scorer=scorer, temperature=lock['ood']['temperature'], pool_names=pool_names(config))
    if config.get('primary_unknown_cohort') == 'curated_leaf':
        mixed = score_locked_ood(lock['ood']['method'], lock['ood']['threshold'],
            reference[known + '_x'], reference[known + '_logits'],
            {name: (final['unknown_final_' + name + '_x'], final['unknown_final_' + name + '_logits'])
             for name in pool_names(config)}, scorer=scorer, temperature=lock['ood']['temperature'], pool_names=pool_names(config))
        report.update(primary_unknown_cohort='curated_leaf', mixed_unknown_final=mixed['unknown_final'],
                      mixed_report_is_secondary_only=True,
                      quality_curation_receipt_sha256=config['inputs'][config['quality_curation_receipt']],
                      quality_screening_is_not_host_or_pathogen_certification=True)
    primary_groups = primary_group_counts(config, grouped, 'unknown_final')
    write_new(output / 'result.json', {**report, 'selection_lock_sha256': sha(lock_path),
        'id_reference': known, 'known_val_reused_for_descriptive_final_unknown_metrics': known == 'known_val',
        'final_cache_sha256': config['inputs'][config['final_cache']],
        'role_groups': {name: len({r['group'] for r in grouped[name]}) for name in final_names},
        'primary_role_groups': primary_groups,
        'low_group_warning': any(n < 20 for n in primary_groups.values()),
        'binomial_ci_unit': 'image; correlated capture groups do not establish independent Bernoulli trials',
        'deployment_promotion': False})


def create_derived_bundle(root, config, output):
    """Publish metadata last, after real checkpoint/index hashes are verified."""
    lock = selection_lock(root, config)
    _scorer, index = load_index(root, config, lock)
    final_report = load(confined(root, config['final_report']))
    lock_sha = sha(confined(root, config['selection_lock']))
    if (final_report.get('selection_lock_sha256') != lock_sha or final_report.get('method_count') != 1
            or final_report.get('locked_threshold') != lock['ood']['threshold']
            or final_report.get('method') != lock['ood']['method'] or final_report.get('final_used_for_selection') is not False):
        raise ValueError('A single-method locked final report is required before packaging')
    source = confined(root, config['bundle'])
    metadata = load(source / 'metadata.json')
    if (sha(source / 'weights.pt') != lock['source_weights_sha256']
            or sha(source / 'metadata.json') != lock['source_metadata_sha256']
            or not metadata.get('development_only') or metadata.get('field_verified') is True
            or metadata.get('validated') is True):
        raise ValueError('Source candidate bytes or development flags differ')
    target = output / 'bundle'
    if target.resolve().is_relative_to(source) or source.is_relative_to(target.resolve()):
        raise ValueError('Derived bundle cannot overlap its source')
    target.mkdir(exist_ok=False)
    shutil.copyfile(source / 'weights.pt', target / 'weights.pt')
    if sha(target / 'weights.pt') != lock['source_weights_sha256']:
        raise ValueError('Copied checkpoint is not byte-identical')
    ood = dict(lock['ood'])
    if index is not None:
        shutil.copyfile(index, target / 'ood_index.npz')
        if sha(target / 'ood_index.npz') != lock['index']['sha256']:
            raise ValueError('Copied OOD index identity changed')
        ood.update(index_file='ood_index.npz', index_sha256=lock['index']['sha256'])
    if sha(source / 'weights.pt') != lock['source_weights_sha256'] or sha(source / 'metadata.json') != lock['source_metadata_sha256']:
        raise ValueError('Source bundle changed during the copy')
    metadata['ood'] = ood
    metadata['ood_attachment'] = {'selection_lock_sha256': lock_sha,
        'source_metadata_sha256': lock['source_metadata_sha256'],
        'source_weights_sha256': lock['source_weights_sha256'],
        'final_report_sha256': config['inputs'][config['final_report']], 'deployment_promotion': False}
    write_new(target / 'metadata.json', metadata)
    write_new(output / 'result.json', {'derived_bundle': target.relative_to(root).as_posix(),
        'weights_sha256': sha(target / 'weights.pt'), 'metadata_sha256': sha(target / 'metadata.json'),
        'ood': ood, 'source_bundle_unchanged': True, 'deployment_promotion': False})
    return target


def execute_phase(config_path, config, args):
    current = identity(ROOT, config_path, config, args.phase)
    approval = load(confined(ROOT, str(args.approval))) if args.approval else {}
    if (not has_accepted_reviewer(approval) or approval.get('conditions_satisfied') is not True
            or approval.get('decision') not in {'approved', 'conditionally_approved'} or approval.get('identity') != current):
        raise PermissionError('Exact independent phase execution approval required')
    output = confined(ROOT, config['output'])
    if not output.is_relative_to(ROOT / 'artifacts/experiments') or output.exists():
        raise ValueError('Each OOD phase needs a fresh experiment directory')
    history = ROOT / 'artifacts/history.zip'
    if history.is_file():
        with zipfile.ZipFile(history) as archive:
            prefix = output.relative_to(ROOT).as_posix()
            if any(name.rstrip('/') == prefix or name.startswith(prefix + '/') for name in archive.namelist()):
                raise FileExistsError('OOD experiment path was already archived')
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / 'identity.json', current)
    write_new(output / 'approval.json', approval)
    sources = {**current['code_sha256'], config_path.relative_to(ROOT).as_posix(): current['config_sha256']}
    with zipfile.ZipFile(output / 'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, expected in sources.items():
            content = (ROOT / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError('Source changed after approval')
            archive.writestr(name, content)
    started = time.monotonic()
    os.environ.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2')
    from scripts.audit_training_overlap import peak_resident_bytes
    def guard():
        if time.monotonic() - started > config['resources']['wall_seconds']:
            raise TimeoutError('OOD phase exceeded wall-time budget')
        if peak_resident_bytes() > config['resources']['max_rss_bytes']:
            raise MemoryError('OOD phase exceeded resident-memory budget')
    grouped = roles(ROOT, config)
    try:
        if args.phase.startswith('export'):
            names = feature_roles(config, final=args.phase == 'export-final', known_final='known_final' in grouped)
            if args.phase == 'export-final':
                selection_lock(ROOT, config)
                lock_path = confined(ROOT, config['selection_lock'])
                write_new(lock_path.parent / 'final-export-started.json', {'selection_lock_sha256': sha(lock_path)})
            export_features(ROOT, config, grouped, names, output, current, guard)
        elif args.phase == 'select':
            select(ROOT, config, grouped, output, current)
        elif args.phase == 'score-final':
            score_final(ROOT, config, grouped, output)
        else:
            create_derived_bundle(ROOT, config, output)
        guard()
        write_new(output / 'process-receipt.json', {'status': 'complete', 'phase': args.phase,
            'worker_pid': os.getpid(), 'elapsed_seconds': time.monotonic() - started,
            'peak_rss_bytes': peak_resident_bytes(), 'classifier_updates': 0, 'deployment_promotion': False})
    except BaseException as error:
        write_new(output / 'process-receipt.json', {'status': 'failed', 'phase': args.phase,
            'error': type(error).__name__ + ': ' + str(error), 'elapsed_seconds': time.monotonic() - started})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--phase', choices=PHASES, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args()
    config_path = confined(ROOT, str(args.config))
    config = load(config_path)
    if not args.execute:
        print(json.dumps(identity(ROOT, config_path, config, args.phase), indent=2))
        return
    receipt = confined(ROOT, config['process_receipt'])
    if not receipt.is_relative_to(ROOT / 'docs/local') or receipt.suffix != '.json':
        raise ValueError('External watchdog receipt must be a fresh docs/local JSON file')
    receipt.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    # Publish the actual worker PID before large input hashing. This tiny log
    # does not authorize model/data access before exact approval has passed.
    write_new(receipt, {'worker_pid': os.getpid(), 'status': 'preflight', 'phase': args.phase})
    try:
        execute_phase(config_path, config, args)
    except BaseException as error:
        receipt.write_text(json.dumps({'worker_pid': os.getpid(), 'status': 'failed', 'phase': args.phase,
            'error': type(error).__name__ + ': ' + str(error), 'elapsed_seconds': time.monotonic() - started}) + '\n', encoding='utf-8')
        raise
    receipt.write_text(json.dumps({'worker_pid': os.getpid(), 'status': 'complete', 'phase': args.phase,
        'elapsed_seconds': time.monotonic() - started, 'deployment_promotion': False}) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

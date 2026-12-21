"""Audited classification ablations using the shared model, data and probe code.

Plans inspect metadata only. Every mutating/executing phase requires an exact
independent approval receipt; no phase opens final-test pixels or promotes models.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ml.agrivision_ml.review import has_accepted_reviewer

CODE = (
    'scripts/classification_ladder.py', 'ml/agrivision_ml/review.py', 'ml/agrivision_ml/model.py',
    'ml/agrivision_ml/train.py', 'ml/agrivision_ml/linear_probe.py',
    'ml/agrivision_ml/augmentation.py', 'ml/agrivision_ml/sampling.py',
    'ml/agrivision_ml/preprocessing/images.py', 'ml/agrivision_ml/gpu_queue.py',
    'ml/agrivision_ml/adaptation.py', 'ml/agrivision_ml/ood.py', 'ml/agrivision_ml/inference.py', 'ml/agrivision_ml/organ.py',
)
FIELDS = ('path', 'label', 'group', 'sha256', 'split')
FIT_PHASES = ('lora-ce', 'lp-ft', 'supcon-ce', 'supcon', 'natural-ce', 'logit-adjustment', 'logitnorm', 'sam')
PHASES = ('prepare', 'admit', 'profile', 'probe', 'dino-probe', 'adaptation-profile', 'loss-profile', 'fusion', *FIT_PHASES)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


def contained(relative):
    target = (ROOT / relative).resolve()
    if not target.is_relative_to(ROOT):
        raise ValueError('Path escapes repository')
    return target


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def csv_content(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: row[k] for k in FIELDS} for row in rows)
    return stream.getvalue().encode('utf-8')


def manifest_path(config):
    return contained(config.get('manifest', config['prepared'] + '/manifest.csv'))


def radish_five_plan(config):
    """Metadata-only derivation; preserves every original four-class role."""
    original = read_csv(ROOT / 'data/radish/prepared/manifest.csv')
    mosaic = read_csv(ROOT / 'data/radish/prepared/unsupported-mosaic.csv')
    sources = {row['path']: row for name in ('sources.csv', 'unsupported-mosaic-sources.csv')
               for row in read_csv(ROOT / 'data/radish/prepared' / name)}
    for row in [*original, *mosaic]:
        source = sources.get(row['path'])
        if source is None or any(source.get(k) != row[k] for k in FIELDS):
            raise ValueError('Source-table identity mismatch')
    selected = [dict(row) for row in original if row['split'] in ('train', 'val')]
    if set(row['group'] for row in mosaic) != set(config['mosaic_group_roles']):
        raise ValueError('Mosaic conservative groups changed')
    for row in mosaic:
        if row['label'] != 'radish_mosaic' or row['split'] != 'test':
            raise ValueError('Unexpected author mosaic lineage')
        selected.append({**row, 'label': 'radish_mosaic_virus', 'split': config['mosaic_group_roles'][row['group']]})
    partitions = {}
    protected = {key for row in original if row['split'] == 'test'
                 for key in ('sha:' + row['sha256'], 'group:' + row['group'])}
    for row in selected:
        source = sources.get(row['path'])
        if source is None or any(row[k] != source[k] for k in ('sha256', 'group')):
            raise ValueError('Missing source-table closure')
        contained(row['path'])  # No stat, image read, decode or reclassification.
        for key in ('sha:' + row['sha256'], 'group:' + row['group']):
            if key in protected:
                raise ValueError('Original four-class final-linked image or group')
            if key in partitions and partitions[key] != row['split']:
                raise ValueError('Group or exact image crosses train/val')
            partitions[key] = row['split']
    labels = set(config['labels'])
    for split in ('train', 'val'):
        if {row['label'] for row in selected if row['split'] == split} != labels:
            raise ValueError('Missing class in fixed development role')
    counts = dict(Counter(row['split'] for row in selected))
    groups = {s: len({r['group'] for r in selected if r['split'] == s}) for s in counts}
    if counts != config['expected_counts_before_global_overlap_exclusion'] or groups != config['expected_groups_before_global_overlap_exclusion']:
        raise ValueError('Fixed support changed; return for independent review')
    before_counts, excluded_count = counts, 0
    if config.get('quarantine'):
        exclusion = config['quarantine']
        if sha(contained(exclusion['path'])) != exclusion['sha256']:
            raise ValueError('Quarantine identity changed')
        quarantined = read_csv(contained(exclusion['path']))
        by_sha = {r['sha256']: r for r in selected if r['split'] == 'train'}
        if len(quarantined) != exclusion['count'] or len({r['sha256'] for r in quarantined}) != exclusion['count']:
            raise ValueError('Quarantine count or uniqueness changed')
        for row in quarantined:
            original_row = by_sha.get(row['sha256'])
            if original_row is None or any(original_row[k] != row[k] for k in ('path', 'label', 'group')):
                raise ValueError('Quarantine does not match fixed train identity')
        excluded = {r['sha256'] for r in quarantined}
        selected = [r for r in selected if r['split'] != 'train' or r['sha256'] not in excluded]
        counts = dict(Counter(r['split'] for r in selected))
        groups = {s: len({r['group'] for r in selected if r['split'] == s}) for s in counts}
        if counts != exclusion['expected_counts_after'] or groups != exclusion['expected_groups_after']:
            raise ValueError('Quarantine changed approved support or group roles')
        excluded_count = len(excluded)
    return selected, {
        'counts': counts, 'groups': groups,
        'counts_before_quarantine': before_counts, 'overlap_removed_against_val_test': excluded_count,
        'by_class_role': {f'{s}/{l}': sum(r['split'] == s and r['label'] == l for r in selected)
                          for s in ('train', 'val') for l in config['labels']},
        'original_four_class_test_excluded': sum(r['split'] == 'test' for r in original),
        'mosaic_previous_role': 'seen_unsupported_diagnostic_retired_for_new_five_class_development',
        'mosaic_groups': config['mosaic_group_roles'], 'low_group_warning': True,
        'development_only': True, 'fresh_final_test_available': False,
        'global_overlap_check': 'required_before_fit',
        'coverage_complete': config.get('quarantine', {}).get('coverage_complete', False),
    }


def admission_plan(config, rows, audit):
    return {'manifest_sha256': hashlib.sha256(csv_content(rows)).hexdigest(),
            'candidate_manifest': config['prepared'] + '/manifest.csv',
            'candidate_manifest_sha256': config['quarantine']['input_manifest_sha256'],
            'quarantine': config['quarantine'], 'inputs': config['inputs'], 'audit': audit,
            'development_only': True, 'low_group_warning': True,
            'current_training_manifest': str(manifest_path(config).relative_to(ROOT).as_posix())}


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def identity(config_path, config, phase):
    """Pin all inputs and code before a reviewer grants an execution phase."""
    for relative, expected in config['inputs'].items():
        if sha(contained(relative)) != expected:
            raise ValueError('Input changed: ' + relative)
    rows, audit = radish_five_plan(config)
    for item in config['pretrained'].values():
        if sha(contained(item['path'])) != item['sha256']:
            raise ValueError('Pinned local pretrained checkpoint changed')
    result = {
        'phase': phase, 'config_sha256': sha(config_path),
        'code_sha256': {p: sha(ROOT / p) for p in CODE},
        'input_sha256': config['inputs'],
        'planned_manifest_sha256': hashlib.sha256(csv_content(rows)).hexdigest(),
        'audit': audit,
        'runtime': {'python': sys.version.split()[0], 'executable': str(Path(sys.executable).resolve()),
                    'packages': {p: version(p) for p in ('torch', 'torchvision', 'timm', 'numpy', 'scikit-learn', 'scipy', 'Pillow')}},
    }
    if phase in ('admit', 'probe', 'dino-probe', 'fusion', *FIT_PHASES):
        prepared = contained(config['prepared'])
        result['prepared'] = {name: sha(prepared / name) for name in ('manifest.csv', 'labels.json', 'provenance.json')}
        result['admitted_manifest_sha256'] = hashlib.sha256(csv_content(rows)).hexdigest()
        result['admission_provenance_sha256'] = hashlib.sha256(json_bytes(admission_plan(config, rows, audit))).hexdigest()
    if phase in FIT_PHASES:
        base = contained(config['output']) / config['fit_recipe']['initial_bundle']
        result['initial_bundle'] = {name: sha(base / name) for name in ('weights.pt', 'metadata.json')}
        profile_phase = config['fit_arms'][phase].get('profile_phase', 'adaptation-profile')
        result['resource_profile_sha256'] = sha(arm_output(config, profile_phase) / 'result.json')
    if phase == 'fusion':
        result['fusion_sources'] = {p: {name: sha(arm_output(config, p) / name) for name in
            ('bundle/weights.pt', 'bundle/metadata.json', 'result.json')} for p in ('dino-probe', *FIT_PHASES)}
    return result


def require_approval(receipt, expected):
    if receipt.get('decision') not in ('approved', 'conditionally_approved'):
        raise PermissionError('Independent execution approval required')
    if receipt.get('identity') != expected or receipt.get('conditions_satisfied') is not True:
        raise PermissionError('Approval does not cover exact phase/config/code/data identity')
    if not has_accepted_reviewer(receipt):
        raise PermissionError('Independent reviewer receipt required')


def new_run(path):
    path = Path(path)
    if not path.resolve().is_relative_to((ROOT / 'artifacts/experiments').resolve()):
        raise ValueError('Experiment output must remain under artifacts/experiments')
    if path.exists():
        raise FileExistsError(path)
    relative = path.relative_to(ROOT).as_posix()
    with zipfile.ZipFile(ROOT / 'artifacts/history.zip') as archive:
        if any(n.rstrip('/') == relative or n.startswith(relative + '/') for n in archive.namelist()):
            raise FileExistsError('Run already present in history.zip')
    path.mkdir(parents=True)


def source_snapshot(config_path, config, expected):
    """One small code archive per code/config identity, reused across all arms."""
    checksums = {**expected['code_sha256'], str(Path(config_path).resolve().relative_to(ROOT).as_posix()): expected['config_sha256']}
    key = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    destination = contained(config['output']) / 'source' / (key + '.zip')
    if destination.exists():
        with zipfile.ZipFile(destination) as archive:
            if set(archive.namelist()) != set(checksums) or any(hashlib.sha256(archive.read(p)).hexdigest() != v for p, v in checksums.items()):
                raise ValueError('Existing shared source snapshot differs')
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        contents = {p: (ROOT / p).read_bytes() for p in checksums}
        if any(hashlib.sha256(contents[p]).hexdigest() != v for p, v in checksums.items()):
            raise ValueError('Source changed after approval check')
        with zipfile.ZipFile(destination, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in contents.items(): archive.writestr(name, content)
    return {'path': destination.relative_to(ROOT).as_posix(), 'sha256': sha(destination), 'files': checksums}


def prepare(config, output):
    rows, audit = radish_five_plan(config)
    destination = contained(config['prepared'])
    crop_root = (ROOT / 'data' / config['crop']).resolve()
    if not destination.is_relative_to(crop_root) or not destination.name.startswith('prepared'):
        raise ValueError('Prepared manifest must remain in its crop prepared directory')
    if destination.exists():
        raise FileExistsError('Refusing to overwrite prepared identity')
    destination.mkdir(parents=True)
    (destination / 'manifest.csv').write_bytes(csv_content(rows))
    write(destination / 'labels.json', {'crop': config['crop'], 'labels': config['labels'], 'organ': 'leaf',
          'development_only': True, 'low_group_warning': True,
          'scope': 'Author-labelled detached radish leaf symptom reference, not pathogen confirmation.'})
    write(destination / 'provenance.json', {'inputs': config['inputs'], 'label_mapping': {'radish_mosaic': 'radish_mosaic_virus'},
          'manifest_sha256': sha(destination / 'manifest.csv'), 'audit': audit})
    write(output / 'result.json', {'status': 'prepared_development_manifest_only', **audit,
          'manifest_sha256': sha(destination / 'manifest.csv'), 'training_executed': False})


def admit(config, output):
    rows, audit = radish_five_plan(config)
    candidate = contained(config['prepared']) / 'manifest.csv'
    if sha(candidate) != config['quarantine']['input_manifest_sha256']:
        raise ValueError('Original five-class candidate changed before admission')
    target, provenance = manifest_path(config), contained(config['prepared']) / 'admission.json'
    if target.exists() or provenance.exists():
        raise FileExistsError('Refusing to replace existing admitted manifest')
    plan = admission_plan(config, rows, audit)
    with target.open('xb') as stream: stream.write(csv_content(rows))
    with provenance.open('xb') as stream: stream.write(json_bytes(plan))
    write(output / 'result.json', {'status': 'admitted_development_metadata_only', **plan, 'training_executed': False})


def setup_runtime(config):
    import torch
    resources = config['resources']
    torch.set_num_threads(resources['cpu_threads'])
    torch.manual_seed(config['recipe']['seed'])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < resources['min_gpu_free_start_bytes']:
        raise RuntimeError('Insufficient CUDA memory; no implicit fallback')
    if shutil.disk_usage(ROOT).free < resources['min_disk_bytes']:
        raise RuntimeError('Insufficient free disk')
    return torch


def memory_check(torch, config):
    r = config['resources']
    if (torch.cuda.max_memory_allocated() > r['max_cuda_allocated_bytes']
            or torch.cuda.max_memory_reserved() > r['max_cuda_reserved_bytes']
            or torch.cuda.mem_get_info()[0] < r['min_gpu_free_bytes']):
        raise RuntimeError('Approved CUDA budget exceeded')


def profile(config, output):
    from ml.agrivision_ml.model import build_model
    from ml.agrivision_ml.train import Images
    torch = setup_runtime(config)
    rows, _ = radish_five_plan(config)
    labels = list(config['labels'])
    chosen = [row for label in labels for row in sorted(
        (r for r in rows if r['split'] == 'train' and r['label'] == label), key=lambda x: x['sha256'])
        [:config['resources']['profile_images_per_class']]]
    recipe = config['recipe']
    dataset = Images(ROOT, chosen, labels, recipe['input_size'], resize='letterbox')
    arch = 'convnext_tiny'
    torch.cuda.reset_peak_memory_stats()
    model = build_model(arch, len(labels), True, input_size=recipe['input_size'],
                        pretrained_weights=contained(config['pretrained'][arch]['path'])).eval().requires_grad_(False).cuda()
    timings = []
    with torch.inference_mode():
        for images, _ in torch.utils.data.DataLoader(dataset, batch_size=recipe['batch_size'], num_workers=0):
            torch.cuda.synchronize(); tick = time.perf_counter()
            logits = model(images.cuda())
            if not torch.isfinite(logits).all():
                raise ValueError('Nonfinite profile logits')
            torch.cuda.synchronize(); timings.append(time.perf_counter() - tick)
            memory_check(torch, config)
    write(output / 'result.json', {'status': 'resource_profile_only', 'fitted': False, 'architecture': arch,
          'images': [{k: r[k] for k in FIELDS} for r in chosen], 'batch_seconds': timings,
          'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
          'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
          'quality_metric': None, 'note': 'Random task head, resource profile only; no accuracy claim.'})


def require_overlap(receipt):
    if not receipt.get('global_overlap_approved') or not receipt.get('overlap_receipt_sha256'):
        raise PermissionError('Fitting requires independent global val/test overlap audit approval')
    overlap = contained(receipt['overlap_receipt'])
    if sha(overlap) != receipt['overlap_receipt_sha256']:
        raise ValueError('Overlap audit receipt changed')


def annotate_metadata(config, bundle):
    """Attach already-reviewed data facts; preserve all scores/release flags."""
    bundle = Path(bundle)
    if not bundle.resolve().is_relative_to(contained(config['output'])):
        raise ValueError('Metadata annotation is restricted to this new run')
    path = bundle / 'metadata.json'
    metadata = load(path)
    if (metadata.get('development_only') is not True or metadata.get('validated') is not False
            or metadata.get('field_verified', False) is not False):
        raise ValueError('This annotation may not change model promotion state')
    facts = {'organ': config['organ'], 'low_group_warning': True,
        'data_admission_sha256': sha(contained(config['prepared']) / 'admission.json'),
        'overlap_removed_against_val_test': config['quarantine']['count'],
        'fingerprint_coverage_complete': config['quarantine']['coverage_complete'],
        'fingerprint_known_missing_protected_identities': config['quarantine']['known_missing_protected_identities'],
        'rejection_calibrated': False}
    changed = {k: v for k, v in facts.items() if metadata.get(k) != v or k not in metadata}
    if not changed:
        return
    before = sha(path)
    metadata.update(changed)
    write(path, metadata)
    write(bundle / 'metadata-annotation.json', {'reason': 'Already-reviewed data and calibration facts only; no prediction/release change.',
        'before_sha256': before, 'after_sha256': sha(path), 'added_or_updated': changed,
        'weights_sha256_unchanged': sha(bundle / 'weights.pt')})


def require_admitted_files(config):
    rows, audit = radish_five_plan(config)
    if sha(manifest_path(config)) != hashlib.sha256(csv_content(rows)).hexdigest():
        raise ValueError('Prepared manifest differs from approved frozen plan')
    expected = hashlib.sha256(json_bytes(admission_plan(config, rows, audit))).hexdigest()
    if sha(contained(config['prepared']) / 'admission.json') != expected:
        raise ValueError('Admission provenance differs from approved frozen plan')
    return rows, audit


def arm_output(config, phase):
    relative = {'prepare': 'data-preparation', 'admit': 'data-admission', 'profile': 'resource-profile', 'probe': 'L0-convnext',
                'dino-probe': 'L2-dino-probe', 'adaptation-profile': 'adaptation-profile', 'loss-profile': 'L3-resource-profile', 'fusion': 'L4-fusion'}
    if phase in FIT_PHASES:
        name = config['fit_arms'][phase]['rung'] + '-' + phase
    else:
        name = relative[phase]
    return contained(config['output']) / name


def adaptation_profile(config, output, deadline, cases_key='adaptation_profile'):
    """Two synthetic optimizer updates per case, discarded; no quality claims."""
    import gc
    import math
    from ml.agrivision_ml.model import build_model
    from ml.agrivision_ml import train
    from ml.agrivision_ml.adaptation import inject_qv_lora
    torch = setup_runtime(config)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unsupported; return for review instead of silently switching precision')
    labels = list(config['labels'])
    selected, _ = radish_five_plan(config)
    counts = [sum(r['split'] == 'train' and r['label'] == label for r in selected) for label in labels]
    records = []

    def one_case(case):
        torch.manual_seed(config['recipe']['seed'])
        torch.cuda.reset_peak_memory_stats()
        architecture = 'dinov2_vitb14_reg4'
        model = build_model(architecture, len(labels), True, input_size=config['recipe']['input_size'],
                            pretrained_weights=contained(config['pretrained'][architecture]['path'])).cuda()
        if case['adaptation'] == 'lora':
            inject_qv_lora(model, rank=config['fit_recipe']['lora_rank'], alpha=config['fit_recipe']['lora_alpha'])
        model.set_grad_checkpointing(True)
        train.configure_adaptation(model, architecture, case['adaptation'], False)
        capture = {}
        if case['train_loss'] == 'supcon':
            model.head.register_forward_pre_hook(lambda _m, values: capture.update(value=values[0]))
        optimizer = train.make_optimizer(model, architecture, .0001, 5.)
        updates = []
        optimizer.register_step_post_hook(lambda *_: updates.append(1))
        args = SimpleNamespace(**{k: v for k, v in case.items() if k != 'id'}, architecture=architecture,
            precision='bf16', max_batches=0, grad_clip=1., deadline=deadline,
            cuda_limits=(config['resources']['max_cuda_allocated_bytes'], config['resources']['max_cuda_reserved_bytes'],
                         config['resources']['min_gpu_free_bytes']), supcon_temperature=.1, supcon_weight=.1,
            label_smoothing=config['fit_recipe'].get('label_smoothing', .03))
        batch, views, size = case['batch_size'], case['training_views'], config['recipe']['input_size']
        shape = (batch, views, 3, size, size) if views > 1 else (batch, 3, size, size)
        loader = [(torch.randn(shape), torch.arange(batch) % len(labels)) for _ in range(case['accumulation_steps'] * 2)]
        torch.cuda.synchronize(); tick = time.perf_counter()
        train._advanced_epoch(model, loader, optimizer, torch.amp.GradScaler('cuda', enabled=False),
                              torch.device('cuda'), args, torch.ones(len(labels), device='cuda'), counts, capture, labels)
        torch.cuda.synchronize(); elapsed = time.perf_counter() - tick
        memory_check(torch, config)
        steps_per_epoch = math.ceil(math.ceil(sum(counts) / batch) / case['accumulation_steps'])
        forecast = config['fit_recipe']['epochs'] * (2. * elapsed / len(updates) * steps_per_epoch + 90.) + 240.
        return {**case, 'status': 'passed_resource_preflight', 'synthetic_optimizer_updates': len(updates),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'total_parameters': sum(p.numel() for p in model.parameters()), 'seconds': elapsed,
                'seconds_per_update_including_warmup': elapsed / len(updates), 'projected_fit_seconds': forecast,
                'projection_policy': '2x measured synthetic train step plus 90s real val per epoch and 240s export; not observed training duration',
                'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(), 'quality_metric': None}

    for case in config[cases_key]:
        if time.monotonic() >= deadline:
            raise TimeoutError('Adaptation profile deadline exceeded')
        try:
            record = one_case(case)
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and 'memory budget exceeded' not in str(exc):
                raise
            record = {**case, 'status': 'rejected_resource_preflight', 'error': str(exc),
                      'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                      'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(), 'quality_metric': None}
        records.append(record)
        write(output / 'result.json', {'status': 'synthetic_resource_profile_only', 'cases': records,
              'scope': 'No real image read; models updated on synthetic noise then discarded. Not fitted disease candidates.'})
        gc.collect(); torch.cuda.empty_cache()


def prediction_evidence(config, bundle, output, deadline, *, cached_features=None):
    import numpy as np
    import torch
    from ml.agrivision_ml import linear_probe
    from ml.agrivision_ml.model import build_model
    from ml.agrivision_ml.train import Images, read_manifest
    metadata = load(bundle / 'metadata.json')
    architecture = metadata['architecture']
    labels = metadata['labels']
    rows = read_manifest(manifest_path(config))
    model = build_model(architecture, len(labels), False, input_size=metadata['input_size']).eval()
    model.load_state_dict(torch.load(bundle / 'weights.pt', map_location='cpu', weights_only=True), strict=True)
    model = model.cuda().requires_grad_(False)
    head = linear_probe.replace_head(model, architecture, torch.nn.Identity())
    values = {}
    for split in ('train', 'val'):
        selected = [r for r in rows if r['split'] == split]
        if cached_features is None:
            vectors, targets = linear_probe.encode(model, ROOT, selected, labels, metadata['input_size'],
                batch_size=config['recipe']['batch_size'], device='cuda', deadline=deadline,
                cuda_limits=(config['resources']['max_cuda_allocated_bytes'], config['resources']['max_cuda_reserved_bytes'],
                             config['resources']['min_gpu_free_bytes']))
        else:
            vectors, targets = cached_features[split + '_x'], cached_features[split + '_y']
        if len(vectors) != len(selected) or not np.array_equal(targets, [labels.index(r['label']) for r in selected]):
            raise ValueError('Cached evidence does not match frozen row order')
        logits = vectors @ head.weight.detach().cpu().numpy().T + head.bias.detach().cpu().numpy()
        values.update({split + '_x': vectors, split + '_y': targets, split + '_logits': logits,
                       split + '_sha256': np.asarray([r['sha256'] for r in selected]),
                       split + '_path': np.asarray([r['path'] for r in selected]),
                       split + '_group': np.asarray([r['group'] for r in selected])})
    linear_probe.replace_head(model, architecture, head)
    model = model.cpu()
    chosen = [r for r in rows if r['split'] == 'val'][:8]
    images = torch.stack([Images(ROOT, chosen, labels, metadata['input_size'], resize=metadata['resize'])[i][0]
                          for i in range(len(chosen))])
    with torch.inference_mode():
        cpu_probability = model(images).softmax(1).numpy()
    expected_logits = values['val_logits'][:len(chosen)]
    expected_probability = np.exp(expected_logits - expected_logits.max(1, keepdims=True))
    expected_probability /= expected_probability.sum(1, keepdims=True)
    error = float(np.abs(cpu_probability - expected_probability).max())
    write(output / 'export-verification.json', {'images': len(chosen), 'max_abs_probability_error': error,
          'tolerance': .0002, 'passed': error <= .0002, 'scope': 'Fixed val rows, functional export parity only.'})
    if error > .0002:
        raise RuntimeError('CPU whole-bundle and saved GPU features do not match')
    np.savez_compressed(output / 'predictions.npz', **values)
    logits, truth = values['val_logits'], values['val_y']
    probabilities = np.exp(logits - logits.max(1, keepdims=True)); probabilities /= probabilities.sum(1, keepdims=True)
    prediction = probabilities.argmax(1)
    report = linear_probe.prediction_metrics(truth, prediction, len(labels))
    confidence = probabilities.max(1)
    ordered = np.sort(probabilities, axis=1)
    accepted = (confidence >= config['recipe']['threshold']) & ((ordered[:, -1] - ordered[:, -2]) >= config['recipe']['margin'])
    ece = 0.
    for lo, hi in zip(np.linspace(0, 1, 16)[:-1], np.linspace(0, 1, 16)[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if mask.any(): ece += float(mask.mean() * abs(confidence[mask].mean() - (prediction[mask] == truth[mask]).mean()))
    groups = values['val_group']
    report['per_group'] = {group: {'images': int((groups == group).sum()),
        'accuracy': float((prediction[groups == group] == truth[groups == group]).mean())} for group in sorted(set(groups))}
    return report, ece, {'display_rule_calibrated': False, 'coverage': float(accepted.mean()),
        'accepted_images': int(accepted.sum()), 'accuracy': float((prediction[accepted] == truth[accepted]).mean()) if accepted.any() else None,
        'note': 'Known val only; cannot establish unknown false acceptance.'}


def probe(config, output, receipt, deadline, architecture='convnext_tiny'):
    from ml.agrivision_ml import linear_probe
    import numpy as np
    require_overlap(receipt)
    setup_runtime(config)
    prepared = contained(config['prepared'])
    rows, audit = require_admitted_files(config)
    r = config['recipe']
    args = SimpleNamespace(data_root=ROOT, manifest=manifest_path(config), labels=prepared / 'labels.json',
        output=output, architecture=architecture, pretrained_weights=contained(config['pretrained'][architecture]['path']),
        development_only=True, sample_weighting=r['sample_weighting'], threshold=r['threshold'], margin=r['margin'],
        input_size=r['input_size'], views=0, augmentation='light', batch_size=r['batch_size'], threads=r['threads'],
        device='cuda', seed=r['seed'], c_values=r['c_values'], require_all_converged=True, deadline=deadline,
        cuda_limits=(config['resources']['max_cuda_allocated_bytes'], config['resources']['max_cuda_reserved_bytes'],
                     config['resources']['min_gpu_free_bytes']))
    linear_probe.run(args)
    annotate_metadata(config, output / 'bundle')
    with np.load(output / 'features.npz', allow_pickle=False) as cached:
        evidence, ece, selective = prediction_evidence(config, output / 'bundle', output, deadline, cached_features=cached)
    rung = 'L0' if architecture == 'convnext_tiny' else 'L2'
    write(output / 'result.json', {
        'run_id': config['run_id'] + '/' + output.name, 'module': 'M3', 'ladder_rung': rung,
        'paper_method': 'frozen_pretrained_linear_probe', 'task': config['task'], 'crop': config['crop'], 'organ': 'leaf',
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'data_manifest_sha256': sha(manifest_path(config)), 'train_sources': ['mendeley-s973cz2jcd-v1'],
        'val_sources': ['mendeley-s973cz2jcd-v1'], 'ood_unknown_source': None,
        'overlap_removed_against_val_test': audit['overlap_removed_against_val_test'], 'auto_screened_pending_human': False,
        'low_group_warning': True, 'used_background_segmentation': False, 'used_synthetic_background': False,
        'num_train_images': audit['counts']['train'], 'num_train_groups': audit['groups']['train'],
        'teacher_backbones': [architecture], 'student_arch': None, 'metrics_in_domain_val': evidence,
        'metrics_ood_domain_val': None, 'ece': ece, 'selective': selective, 'ood_rejection': None,
        'cpu_2thread_p50_ms': None, 'cpu_2thread_p95_ms': None, 'peak_rss_mb': None,
        'gate_status': 'EXPERIMENTAL_ONLY', 'review_agent_verdict': 'pending_result_review',
        'notes': config['method_notes']})


def fit(config, phase, output, receipt, deadline):
    """All adaptation arms call the one maintained shared training loop."""
    from ml.agrivision_ml import train
    require_overlap(receipt)
    torch = setup_runtime(config)
    arm = config['fit_arms'][phase]
    profile_phase = arm.get('profile_phase', 'adaptation-profile')
    profiles = load(arm_output(config, profile_phase) / 'result.json')['cases']
    profile = next((r for r in profiles if r['id'] == arm['profile']), None)
    if profile is None or profile['status'] != 'passed_resource_preflight':
        raise PermissionError('Required synthetic resource preflight did not pass')
    if profile['projected_fit_seconds'] > config['resources']['fit_seconds']:
        raise RuntimeError('Observed resource preflight cannot complete fixed horizon within approved budget')
    prepared, recipe, common = contained(config['prepared']), config['recipe'], config['fit_recipe']
    rows, audit = require_admitted_files(config)
    source = contained(config['output']) / common['initial_bundle']
    arguments = ['--data-root', str(ROOT), '--manifest', str(manifest_path(config)),
        '--labels', str(prepared / 'labels.json'), '--output', str(output / 'bundle'),
        '--architecture', 'dinov2_vitb14_reg4', '--pretrained-weights', str(contained(config['pretrained']['dinov2_vitb14_reg4']['path'])),
        '--initial-weights', str(source / 'weights.pt'), '--input-size', str(recipe['input_size']), '--resize', 'letterbox',
        '--augmentation', common['augmentation'], '--epochs', str(common['epochs']), '--patience', str(common['epochs'] + 1),
        '--freeze-epochs', '0', '--precision', common['precision'], '--workers', '0', '--threads', str(recipe['threads']),
        '--seed', str(recipe['seed']), '--grad-clip', str(common['grad_clip']), '--development-only', '--device', 'cuda']
    for key in ('adaptation', 'batch_size', 'accumulation_steps', 'training_views', 'train_loss', 'sam_rho',
                'lr', 'head_lr_multiplier', 'sampling', 'class_weight_power'):
        arguments.extend(['--' + key.replace('_', '-'), str(arm[key])])
    for key in ('lora_rank', 'lora_alpha', 'supcon_temperature', 'supcon_weight', 'logitnorm_temperature', 'logit_adjustment_tau', 'label_smoothing'):
        arguments.extend(['--' + key.replace('_', '-'), str(common[key])])
    if common['gradient_checkpointing']:
        arguments.append('--gradient-checkpointing')
    args = train.parser().parse_args(arguments)
    args.deadline = deadline
    args.cuda_limits = (config['resources']['max_cuda_allocated_bytes'], config['resources']['max_cuda_reserved_bytes'],
                        config['resources']['min_gpu_free_bytes'])
    write(output / 'training-command.json', {'arguments': arguments, 'deadline_monotonic': deadline})
    metadata = train.train(args)
    metadata.update({'development_only': True, 'low_group_warning': True, 'field_verified': False, 'organ': 'leaf',
                     'threshold': recipe['threshold'], 'margin': recipe['margin'], 'rejection_calibrated': False,
                     'release_stage': 'development', 'weights_sha256': sha(output / 'bundle/weights.pt')})
    write(output / 'bundle/metadata.json', metadata)
    annotate_metadata(config, output / 'bundle')
    import gc
    gc.collect(); torch.cuda.empty_cache()
    validation, ece, selective = prediction_evidence(config, output / 'bundle', output, deadline)
    write(output / 'result.json', {'run_id': config['run_id'] + '/' + output.name, 'module': 'M3',
        'ladder_rung': arm['rung'], 'paper_method': phase, 'task': config['task'], 'crop': config['crop'], 'organ': 'leaf',
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'data_manifest_sha256': sha(manifest_path(config)), 'train_sources': ['mendeley-s973cz2jcd-v1'],
        'val_sources': ['mendeley-s973cz2jcd-v1'], 'ood_unknown_source': None,
        'overlap_removed_against_val_test': audit['overlap_removed_against_val_test'], 'auto_screened_pending_human': False, 'low_group_warning': True,
        'used_background_segmentation': False, 'used_synthetic_background': False,
        'num_train_images': audit['counts']['train'], 'num_train_groups': audit['groups']['train'],
        'teacher_backbones': ['dinov2_vitb14_reg4'], 'student_arch': None, 'metrics_in_domain_val': validation,
        'metrics_ood_domain_val': None, 'ece': ece, 'selective': selective, 'ood_rejection': None,
        'cpu_2thread_p50_ms': None, 'cpu_2thread_p95_ms': None, 'peak_rss_mb': None,
        'gate_status': 'EXPERIMENTAL_ONLY', 'review_agent_verdict': 'pending_result_review',
        'notes': [*config['method_notes'], common['selection'],
                  'SupCon uses negatives within its microbatch; accumulation does not create a larger contrastive pool.']})


def fusion(config, output, receipt, deadline):
    import gc
    import numpy as np
    import torch
    from ml.agrivision_ml.adaptation import assert_fusion_compatible, average_state_dicts
    from ml.agrivision_ml.model import build_model
    from ml.agrivision_ml.train import Images, metrics
    require_overlap(receipt)
    setup_runtime(config)
    rows, _ = require_admitted_files(config)
    source_phases = ('dino-probe', *FIT_PHASES)
    source_bundles = {p: arm_output(config, p) / 'bundle' for p in source_phases}
    metadata = {p: load(b / 'metadata.json') for p, b in source_bundles.items()}
    assert_fusion_compatible(list(metadata.values()))
    if any(m['architecture'] != config['fusion']['expected_architecture']
           or m['manifest_sha256'] != sha(manifest_path(config)) or m['development_only'] is not True for m in metadata.values()):
        raise ValueError('Fusion source architecture, data or development identity differs')
    reports = {p: load(arm_output(config, p) / 'result.json') for p in source_phases}
    ranked = sorted(FIT_PHASES, key=lambda p: (-reports[p]['metrics_in_domain_val']['macro_f1'], FIT_PHASES.index(p)))
    reference = metadata[ranked[0]]
    labels = reference['labels']
    model = build_model(reference['architecture'], len(labels), False, input_size=reference['input_size']).eval().requires_grad_(False).cuda()
    loader = torch.utils.data.DataLoader(Images(ROOT, [r for r in rows if r['split'] == 'val'], labels,
        reference['input_size'], resize=reference['resize']), batch_size=config['recipe']['batch_size'], num_workers=0)

    @torch.inference_mode()
    def evaluate(state):
        model.load_state_dict(state, strict=True)
        matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
        for images, targets in loader:
            if time.monotonic() >= deadline: raise TimeoutError('Fusion evaluation deadline exceeded')
            logits = model(images.cuda())
            if not torch.isfinite(logits).all(): raise ValueError('Nonfinite fusion logits')
            np.add.at(matrix, (targets.numpy(), logits.argmax(1).cpu().numpy()), 1)
            memory_check(torch, config)
        return metrics(matrix)

    def state(phase):
        return torch.load(source_bundles[phase] / 'weights.pt', map_location='cpu', weights_only=True)

    lp, tuned = state('dino-probe'), state(ranked[0])
    curve, wise_state, wise_report, wise_alpha = [], None, None, None
    for alpha in config['fusion']['alphas']:
        candidate = average_state_dicts([lp, tuned], [1. - alpha, alpha])
        validation = evaluate(candidate)
        curve.append({'alpha': alpha, 'validation': validation})
        if wise_report is None or validation['macro_f1'] > wise_report['macro_f1']:
            wise_state, wise_report, wise_alpha = candidate, validation, alpha
        write(output / 'wise-ft-curve.json', {'lp_source': 'dino-probe', 'ft_source': ranked[0], 'curve': curve})
    del lp, tuned
    accepted = [ranked[0]]
    soup_state, soup_report, attempts = state(ranked[0]), reports[ranked[0]]['metrics_in_domain_val'], []
    for phase in ranked[1:]:
        candidate = average_state_dicts([soup_state, state(phase)], [len(accepted) / (len(accepted) + 1), 1. / (len(accepted) + 1)])
        validation = evaluate(candidate)
        keep = validation['macro_f1'] >= soup_report['macro_f1']
        attempts.append({'candidate': phase, 'accepted': keep, 'validation': validation})
        if keep:
            soup_state, soup_report = candidate, validation
            accepted.append(phase)
        write(output / 'model-soup-search.json', {'ranked': ranked, 'accepted': accepted, 'attempts': attempts})
    variants = [('wise-ft', wise_state, wise_report, ['dino-probe', ranked[0]], [1. - wise_alpha, wise_alpha]),
                ('model-soup', soup_state, soup_report, accepted, [1. / len(accepted)] * len(accepted))]
    del model, loader
    gc.collect(); torch.cuda.empty_cache()
    complete = []
    for name, weights, validation, contributors, coefficients in variants:
        destination = output / name
        bundle = destination / 'bundle'; bundle.mkdir(parents=True)
        torch.save(weights, bundle / 'weights.pt')
        inference_keys = ('schema_version', 'crop', 'task', 'architecture', 'labels', 'label_names',
                          'input_size', 'normalization', 'resize', 'threshold', 'margin', 'temperature')
        meta = {key: reference[key] for key in inference_keys if key in reference}
        meta.update({'version': datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'), 'organ': 'leaf',
            'validated': False, 'development_only': True, 'field_verified': False, 'low_group_warning': True,
            'release_stage': 'development', 'manifest_sha256': sha(manifest_path(config)),
            'validation': validation, 'method': name, 'fusion': {'policy': config['fusion']['selection'],
                'contributors': [{'phase': p, 'weights_sha256': sha(source_bundles[p] / 'weights.pt'), 'coefficient': c}
                                 for p, c in zip(contributors, coefficients)]}})
        write(bundle / 'metadata.json', meta)
        annotate_metadata(config, bundle)
        validation, ece, selective = prediction_evidence(config, bundle, destination, deadline)
        result = {**reports[ranked[0]], 'run_id': config['run_id'] + '/' + output.name + '/' + name,
            'ladder_rung': 'L4', 'paper_method': name, 'metrics_in_domain_val': validation, 'ece': ece, 'selective': selective,
            'notes': [*config['method_notes'], config['fusion']['selection']],
            'review_agent_verdict': 'pending_result_review'}
        write(destination / 'result.json', result)
        complete.append({'name': name, 'bundle': str(bundle.relative_to(ROOT).as_posix()), 'result': result})
    winner = max(complete, key=lambda v: v['result']['metrics_in_domain_val']['macro_f1'])
    write(output / 'result.json', {**winner['result'], 'run_id': config['run_id'] + '/' + output.name,
        'selected_bundle': winner['bundle'], 'variants': [{'name': v['name'], 'bundle': v['bundle'],
            'val_macro_f1': v['result']['metrics_in_domain_val']['macro_f1']} for v in complete],
        'best_single_val_f1': reports[ranked[0]]['metrics_in_domain_val']['macro_f1']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiments/leaf-ladder.json')
    parser.add_argument('--phase', choices=PHASES, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = load(args.config)
    current = identity(args.config, config, args.phase)
    if not args.execute:
        print(json.dumps(current, ensure_ascii=False, indent=2)); return
    if args.approval is None:
        parser.error('--execute requires --approval')
    receipt = load(args.approval)
    require_approval(receipt, current)
    output = arm_output(config, args.phase)
    if args.worker:
        if args.phase in ('prepare', 'admit'):
            if args.phase == 'prepare': prepare(config, output)
            else: admit(config, output)
        else:
            from ml.agrivision_ml.gpu_queue import gpu_lease
            with gpu_lease(ROOT / '.cache/gpu-queue.lock', config['run_id'] + '/' + args.phase,
                           timeout=30., receipt=output / 'gpu-lease.json'):
                if args.phase == 'profile': profile(config, output)
                elif args.phase == 'adaptation-profile': adaptation_profile(config, output, args.deadline)
                elif args.phase == 'loss-profile': adaptation_profile(config, output, args.deadline, cases_key='loss_profile')
                elif args.phase == 'fusion': fusion(config, output, receipt, args.deadline)
                elif args.phase in FIT_PHASES: fit(config, args.phase, output, receipt, args.deadline)
                else: probe(config, output, receipt, args.deadline,
                            architecture='convnext_tiny' if args.phase == 'probe' else 'dinov2_vitb14_reg4')
        return
    new_run(output)
    write(output / 'source-snapshot.json', source_snapshot(args.config, config, current))
    write(output / 'identity.json', current)
    write(output / 'approval.json', receipt)
    budget = config['resources']['fit_seconds' if args.phase in FIT_PHASES else args.phase + '_seconds']
    started = time.monotonic()
    command = [sys.executable, '-u', str(Path(__file__).resolve()), '--config', str(args.config.resolve()),
               '--phase', args.phase, '--execute', '--approval', str(args.approval.resolve()), '--worker',
               '--deadline', str(started + budget - 5)]
    status, returncode = 'failed', None
    try:
        with (output / 'execution.log').open('x', encoding='utf-8') as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=budget,
                                    creationflags=0x08000000 if os.name == 'nt' else 0, check=False,
                                    env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        returncode = result.returncode
        status = 'completed' if returncode == 0 else 'failed'
        if returncode:
            raise RuntimeError(f'Worker exited {returncode}; see {output}/execution.log')
    except subprocess.TimeoutExpired:
        status = 'deadline_exceeded'; raise
    finally:
        write(output / 'process-receipt.json', {'phase': args.phase, 'status': status, 'returncode': returncode,
              'wall_seconds': time.monotonic() - started, 'hard_budget_seconds': budget,
              'finished_utc': datetime.now(timezone.utc).isoformat(), 'automatic_retry': False})


if __name__ == '__main__':
    main()

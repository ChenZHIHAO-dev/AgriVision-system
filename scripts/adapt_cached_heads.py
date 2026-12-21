"""Reviewed CPU head experiments on immutable frozen feature matrices.

The shared head_adaptation module owns optimization; teacher_features owns data,
source weights and coordinate checks. No encoder or image training occurs here.
"""
import argparse
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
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
METHODS = ('affine_ce', 'logitnorm', 'factorized_ce', 'supcon')
CODE = ('scripts/adapt_cached_heads.py', 'ml/agrivision_ml/review.py', 'scripts/Invoke-BoundedWorker.ps1',
        'ml/agrivision_ml/head_adaptation.py', 'ml/agrivision_ml/train.py',
        'ml/agrivision_ml/adaptation.py', 'ml/agrivision_ml/ood.py',
        'ml/agrivision_ml/distillation_data.py',
        'ml/agrivision_ml/augmentation.py', 'ml/agrivision_ml/inference.py',
        'ml/agrivision_ml/organ.py', 'ml/agrivision_ml/leaf_gate.py', 'ml/agrivision_ml/model.py', 'ml/agrivision_ml/__init__.py')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def confined(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()): raise ValueError('Cached-head path escapes repository')
    return path


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def source_plan(root, config):
    spec = config['source_plan']; path = confined(root, spec['path'])
    if sha(path) != spec['sha256']: raise ValueError('Source feature/weighting plan changed')
    return path, load(path)


def identity(root, path, config, phase):
    from ml.agrivision_ml.teacher_features import identity as feature_identity

    if config['device'] != 'cpu' or config['threads'] != 2: raise ValueError('Cached heads require CPU2')
    source_path, source = source_plan(root, config)
    files = dict(config['inputs'])
    if not {config['initial_head'], config['initial_metadata']}.issubset(files):
        raise ValueError('Initial head and class/manifest metadata must be pinned')
    for name, expected in files.items():
        if sha(confined(root, name)) != expected: raise ValueError('Cached-head input changed: ' + name)
    if phase == 'interpolate':
        for method in METHODS:
            base = confined(root, config['output']) / method
            for name in ('result.json', 'head.npz'):
                relative = (base / name).relative_to(root).as_posix(); files[relative] = sha(base / name)
    if phase == 'knn':
        required = {config['locked_head'], config['locked_metadata'], config['unknown_reference']['manifest']}
        required.update(spec['path'] for spec in config['unknown_features'])
        for spec in config['unknown_features']:
            for kind in ('known_source', 'unknown_source'):
                evidence = spec[kind]
                required.add(evidence['path'])
                if config['knn_inputs'].get(evidence['path']) != evidence['sha256']:
                    raise ValueError('Encoder source evidence must be pinned with its declared identity')
        if not required.issubset(config['knn_inputs']): raise ValueError('Every KNN head/pool/cache input must be pinned')
        for name, expected in config['knn_inputs'].items():
            if sha(confined(root, name)) != expected: raise ValueError('Locked KNN diagnostic input changed')
            files[name] = expected
    if phase == 'export':
        required = {config['locked_head'], config['locked_metadata']}
        if not required.issubset(config['export_inputs']):
            raise ValueError('Train-target export must pin the locked head and its coordinates')
        for name, expected in config['export_inputs'].items():
            if sha(confined(root, name)) != expected: raise ValueError('Locked train-target export input changed')
            files[name] = expected
    return {'phase': phase, 'config_sha256': sha(path), 'source_identity': feature_identity(root, source_path, source, 'fit'),
            'code_sha256': {p: sha(root / p) for p in CODE}, 'input_sha256': files,
            'runtime': {'python': sys.version.split()[0], 'executable': str(Path(sys.executable).resolve()),
                        'packages': {p: version(p) for p in ('numpy', 'torch', 'scikit-learn', 'scipy')}}}


def matrices(root, config):
    from ml.agrivision_ml.teacher_features import combine_blocks, feature_inputs, rows_for_plan, sample_weights

    _, plan = source_plan(root, config); rows = rows_for_plan(root, plan)
    cached = plan.get('feature_input')
    path = confined(root, cached['path']) if cached else confined(root, plan['output']) / 'extract/features.npz'
    data = feature_inputs(path, rows, plan['labels'], ladder_metadata=bool(cached and cached.get('ladder_metadata')),
                          normalize_l2=bool(cached and cached.get('normalize_l2')))
    hashes = [sha(path)]
    if cached and cached.get('secondary'):
        secondary = cached['secondary']; second_path = confined(root, secondary['path'])
        extra = feature_inputs(second_path, rows, plan['labels'], ladder_metadata=bool(secondary.get('ladder_metadata')),
                               normalize_l2=bool(secondary.get('normalize_l2')))
        hashes.append(sha(second_path))
        for split in ('train', 'val'):
            data[split + '_x'] = combine_blocks(data[split + '_x'], extra[split + '_x'], cached.get('block_weights'))
    coordinates = {'manifest_sha256': plan['manifest_sha256'], 'feature_sha256': hashes,
                   'block_weights': cached.get('block_weights') if cached else None, 'labels': plan['labels']}
    feature_id = hashlib.sha256(json.dumps(coordinates, sort_keys=True).encode()).hexdigest()
    weights, weighting = sample_weights(plan, rows, plan['labels'])
    return plan, rows, data, weights, weighting, feature_id


def read_head(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'weight', 'bias'}: raise ValueError('Expected one affine head')
        return data['weight'], data['bias']


def execute(root, config, phase, output):
    import numpy as np
    import torch
    from ml.agrivision_ml.head_adaptation import fit_head, interpolate_heads
    from ml.agrivision_ml.teacher_features import fit as fit_linear_probe, selection_score, validation_metrics

    torch.set_num_threads(2); torch.set_num_interop_threads(2)
    if phase == 'linear-probe':
        _, plan = source_plan(root, config)
        fit_linear_probe(root, plan, output, time.monotonic() + config['resources']['fit_seconds'] - 10)
        return
    plan, rows, data, weights, weighting, feature_id = matrices(root, config)
    labels = plan['labels']; val_rows = [r for r in rows if r['split'] == 'val']
    initial_w, initial_b = read_head(confined(root, config['initial_head']))
    initial_metadata = load(confined(root, config['initial_metadata']))
    if initial_metadata['labels'] != labels or initial_metadata['manifest_sha256'] != plan['manifest_sha256']:
        raise ValueError('Initial head uses different class/training coordinates')

    def report(logits): return validation_metrics(val_rows, data['val_y'], logits.argmax(1), labels)
    def score(logits): return selection_score(plan, report(logits))

    if phase == 'export':
        export_targets(root, config, output, plan, rows, data, feature_id)
        return
    if phase in METHODS:
        callback_history = []
        def optimizer_score(logits):
            metrics = report(logits)
            raw = selection_score(plan, metrics)
            eligible = raw >= 0
            value = raw if eligible else 0.
            callback_history.append({'epoch': len(callback_history), 'eligible': eligible,
                                     'raw_selection_score': raw, 'optimizer_score': value,
                                     'validation_by_source': metrics})
            return value
        fitted = fit_head(data['train_x'], data['train_y'], data['val_x'], data['val_y'], initial_w, initial_b,
            method=phase, sample_weights=weights, score_fn=optimizer_score, labels=labels,
            deadline=time.monotonic() + config['resources']['fit_seconds'] - 10, **config['fit'])
        weight, bias = fitted.pop('weight'), fitted.pop('bias')
        selected_metrics = report(data['val_x'] @ weight.T + bias)
        raw_score = selection_score(plan, selected_metrics)
        summary = {**fitted, 'validation_by_source': selected_metrics, 'selection_eligible': raw_score >= 0,
                   'raw_selection_score': raw_score, 'callback_history': callback_history,
                   'score_protocol': 'Ineligible negative source-floor scores map to0 only inside shared optimizer callback; eligibility is checked again before any head export.'}
    elif phase == 'interpolate':
        candidates = [(method, load(confined(root, config['output']) / method / 'result.json')) for method in METHODS]
        method, chosen = max(candidates, key=lambda pair: pair[1]['selection_score'])
        if chosen['feature_identity'] != feature_id or chosen['labels'] != labels:
            raise ValueError('Interpolation inputs do not share the exact feature/class axes')
        selected_w, selected_b = read_head(confined(root, config['output']) / method / 'head.npz')
        best, search = None, []
        for alpha in config['interpolation_alphas']:
            w, b = interpolate_heads(initial_w, initial_b, selected_w, selected_b, alpha,
                labels_a=labels, labels_b=labels, feature_identity_a=feature_id, feature_identity_b=chosen['feature_identity'])
            logits = data['val_x'] @ w.T + b; metric = report(logits); value = score(logits)
            search.append({'alpha': alpha, 'selection_score': value, 'validation_by_source': metric})
            if best is None or value > best[0]: best = (value, alpha, w, b, metric)
        value, alpha, weight, bias, metric = best
        summary = {'method': 'head_only_wise_ft_inspired', 'selected_arm': method, 'alpha': alpha,
                   'selection_score': value, 'validation_by_source': metric, 'search': search,
                   'encoder_interpolation': False, 'heterogeneous_weight_fusion': False}
    else:
        run_knn(root, config, output, plan, data, feature_id, val_rows=val_rows)
        return
    if summary.get('selection_eligible') is False:
        write(output / 'result.json', {**summary, 'status': 'no_eligible_selected_candidate',
              'selected_epoch': None, 'head_exported': False, 'labels': labels,
              'manifest_sha256': plan['manifest_sha256'], 'feature_identity': feature_id,
              'device': 'cpu', 'threads': 2, 'encoder_updates': 0, 'image_pixels_read': 0,
              'development_only': True, 'field_verified': False, 'limitations': config['limitations']})
        return
    np.savez_compressed(output / 'head.npz', weight=weight, bias=bias)
    np.savez_compressed(output / 'predictions.npz', train_logits=data['train_x'] @ weight.T + bias,
        val_logits=data['val_x'] @ weight.T + bias, train_sha256=data['train_sha256'], val_sha256=data['val_sha256'])
    metadata = {'labels': labels, 'manifest_sha256': plan['manifest_sha256'], 'feature_identity': feature_id,
                'teacher': 'frozen_encoder_affine_head', 'phase': phase,
                'method': summary.get('method', phase), 'development_only': True}
    write(output / 'metadata.json', metadata)
    sampling = {**weighting, 'replacement': True, 'draws_per_epoch': len(data['train_y']),
                'implementation': 'Train-only source probabilities, multinomial replacement draws, uniform CE loss weights.',
                'scope': 'Source plan supplies probabilities; the optimizer makes N replacement draws per epoch.'} if phase in METHODS else weighting
    write(output / 'result.json', {**summary, **metadata, 'sampling': sampling, 'device': 'cpu', 'threads': 2,
        'encoder_updates': 0, 'image_pixels_read': 0, 'unknown_or_external_selection': False,
        'head_sha256': sha(output / 'head.npz'), 'predictions_sha256': sha(output / 'predictions.npz'),
        'low_group_warning': True, 'field_verified': False, 'limitations': config['limitations']})


def export_targets(root, config, output, plan, rows, data, feature_id):
    """Write one locked target stream for original-train rows, then validate its reader."""
    import numpy as np
    from ml.agrivision_ml.distillation_data import TeacherCache

    metadata = load(confined(root, config['locked_metadata']))
    if (metadata['labels'] != plan['labels'] or metadata['manifest_sha256'] != plan['manifest_sha256']
            or metadata['feature_identity'] != feature_id):
        raise ValueError('Train targets require a locked head on the exact current feature axes')
    w, b = read_head(confined(root, config['locked_head']))
    if w.shape != (len(plan['labels']), data['train_x'].shape[1]) or b.shape != (len(plan['labels']),):
        raise ValueError('Train target head dimensions differ')
    target_path = output / 'teacher-train.npz'
    np.savez_compressed(target_path, train_x=data['train_x'].astype(np.float32),
        train_logits=(data['train_x'] @ w.T + b).astype(np.float32),
        train_y=data['train_y'], train_sha256=data['train_sha256'])
    value = {'labels': plan['labels'], 'manifest_sha256': plan['manifest_sha256'],
        'feature_identity': feature_id, 'source_plan': config['source_plan'],
        'locked_head_sha256': sha(confined(root, config['locked_head'])),
        'teacher': 'single_composite_feature_teacher' if plan.get('feature_input', {}).get('secondary')
            else 'single_frozen_encoder_head_teacher',
        'teacher_target_streams': 1, 'development_only': True, 'train_only': True}
    train_rows = [r for r in rows if r['split'] == 'train']
    teacher = TeacherCache.load(target_path, value, train_rows, plan['labels'],
        expected_sha256=sha(target_path), manifest_sha256=plan['manifest_sha256'])
    write(output / 'metadata.json', value)
    write(output / 'result.json', {**value, 'train_rows': len(train_rows),
        'feature_width': teacher.features.shape[1], 'target_sha256': sha(target_path),
        'metadata_sha256': sha(output / 'metadata.json'), 'validation_targets_exported': False,
        'encoder_updates': 0, 'head_updates': 0, 'image_pixels_read': 0,
        'reader_row_alignment_verified': True, 'limitations': config['limitations']})


def reference_matrix(root, config, plan, pool):
    import numpy as np
    from ml.agrivision_ml.teacher_features import combine_blocks

    def source_config(spec):
        path = confined(root, spec['path'])
        if sha(path) != spec['sha256']: raise ValueError('Encoder source snapshot changed')
        with zipfile.ZipFile(path) as archive:
            return json.loads(archive.read(spec['config_member']).decode('utf-8'))

    known = plan.get('feature_input') or {'path': plan['output'] + '/extract/features.npz'}
    blocks = [known] + ([known['secondary']] if known.get('secondary') else [])
    if len(blocks) != len(config['unknown_features']):
        raise ValueError('Known and unknown feature blocks differ')
    coordinates = ('teacher', 'weights_sha256', 'input_size', 'preprocessing', 'feature_normalization', 'foreground')
    arrays = []
    for block, spec in zip(blocks, config['unknown_features'], strict=True):
        known_config, unknown_config = (source_config(spec[k]) for k in ('known_source', 'unknown_source'))
        if (any(known_config.get(k) != unknown_config.get(k) for k in coordinates)
                or known_config['output'] + '/extract/features.npz' != block['path']
                or unknown_config['output'] + '/unknown/features.npz' != spec['path']
                or unknown_config['unknown_reference']['sha256'] != config['unknown_reference']['sha256']):
            raise ValueError('Known and unknown encoders or preprocessing coordinates differ')
        with np.load(confined(root, block['path']), allow_pickle=False) as values:
            width = values['train_x'].shape[1]
        with np.load(confined(root, spec['path']), allow_pickle=False) as values:
            if set(values.files) != {'unknown_x', 'unknown_y', 'unknown_sha256'}:
                raise ValueError('KNN far references require explicit unknown-only arrays')
            x = values['unknown_x']
            if (x.ndim != 2 or x.shape != (len(pool), width) or not np.isfinite(x).all()
                    or values['unknown_y'].shape != (len(pool),)
                    or values['unknown_sha256'].tolist() != [r['sha256'] for r in pool]
                    or not (values['unknown_y'] == -1).all()): raise ValueError('Unknown reference coordinates differ')
            arrays.append(x)
    if len(arrays) == 2 and config['unknown_block_weights'] != known.get('block_weights'):
        raise ValueError('Unknown feature blocks use different fusion weights')
    return arrays[0] if len(arrays) == 1 else combine_blocks(*arrays, config['unknown_block_weights'])


def run_knn(root, config, output, plan, data, feature_id, *, val_rows):
    import numpy as np
    from ml.agrivision_ml.ood import KNNIndex, calibrate_threshold, evaluate_ood
    from ml.agrivision_ml.teacher_features import unknown_rows

    pool = unknown_rows(root, {**plan, 'unknown_reference': config['unknown_reference']})
    unknown = reference_matrix(root, config, plan, pool)
    w, b = read_head(confined(root, config['locked_head']))
    metadata = load(confined(root, config['locked_metadata']))
    if (metadata['labels'] != plan['labels'] or metadata['manifest_sha256'] != plan['manifest_sha256']
            or metadata['feature_identity'] != feature_id): raise ValueError('KNN diagnostic head was not locked on these exact axes')
    index = KNNIndex(k=config['knn_k']).fit(data['train_x'], split='train')
    known_scores, unknown_scores = index.score(data['val_x']), index.score(unknown)
    threshold = calibrate_threshold(known_scores, coverage=config['known_coverage'], split='val')
    logits = data['val_x'] @ w.T + b; unknown_logits = unknown @ w.T + b
    def confidence(values):
        p = np.exp(values - values.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        ranked = np.sort(p, axis=1)
        return (ranked[:, -1] >= config['confidence_threshold']) & (ranked[:, -1] - ranked[:, -2] >= config['confidence_margin'])
    accepted = known_scores <= threshold; joint = accepted & confidence(logits)
    unknown_accepted = unknown_scores <= threshold; unknown_joint = unknown_accepted & confidence(unknown_logits)
    if len(val_rows) != len(known_scores): raise ValueError('Known score row metadata differs')
    per_source = {}
    for source in sorted({r['source'] for r in val_rows}):
        mask = np.array([r['source'] == source for r in val_rows])
        accepted_mask, joint_mask = mask & accepted, mask & joint
        per_source[source] = {'images': int(mask.sum()),
            'declared_groups': len({r['group'] for r in val_rows if r['source'] == source}),
            'ood_only_accepts': int(accepted_mask.sum()), 'joint_accepts': int(joint_mask.sum()),
            'ood_only_coverage': float(accepted[mask].mean()), 'joint_coverage': float(joint[mask].mean()),
            'ood_only_accepted_accuracy': float((logits.argmax(1)[accepted_mask] == data['val_y'][accepted_mask]).mean())
                if accepted_mask.any() else None,
            'joint_accepted_accuracy': float((logits.argmax(1)[joint_mask] == data['val_y'][joint_mask]).mean())
                if joint_mask.any() else None}
    index.save(output / 'knn-index.npz')
    np.savez_compressed(output / 'scores.npz', known_scores=known_scores, unknown_scores=unknown_scores,
        known_accept=accepted, joint_known_accept=joint, unknown_accept=unknown_accepted,
        joint_unknown_accept=unknown_joint, unknown_sha256=np.array([r['sha256'] for r in pool]),
        known_sha256=data['val_sha256'], known_y=data['val_y'], known_logits=logits, unknown_logits=unknown_logits)
    write(output / 'result.json', {'method': 'knn', 'k': config['knn_k'], 'threshold': threshold,
        'feature_identity': feature_id, 'metrics': evaluate_ood(known_scores, unknown_scores, threshold=threshold),
        'ood_only_known_coverage': float(accepted.mean()), 'joint_known_coverage': float(joint.mean()),
        'joint_known_accuracy': float((logits.argmax(1)[joint] == data['val_y'][joint]).mean()) if joint.any() else None,
        'ood_only_unknown_accepts': int(unknown_accepted.sum()), 'joint_unknown_accepts': int(unknown_joint.sum()),
        'known_per_source': per_source,
        'unknown_count': len(pool), 'unknown_scope': 'seen_far_other_species_reference_only',
        'model_or_threshold_selection_on_unknown': False, 'deployment_promotion': False,
        'development_only': True, 'low_group_warning': True, 'limitations': config['limitations']})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--phase', choices=(*METHODS, 'linear-probe', 'interpolate', 'knn', 'export'), required=True)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--approval', type=Path)
    args = parser.parse_args(); config = load(args.config)
    os.environ.update({'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': ''})
    output = confined(ROOT, config['output']) / args.phase
    if not output.is_relative_to(ROOT / 'artifacts/experiments'): raise ValueError('Output belongs in experiments')
    if args.execute:
        if args.approval is None: parser.error('--execute requires exact approval and external watchdog')
        with zipfile.ZipFile(ROOT / 'artifacts/history.zip') as archive:
            if any(n.startswith(output.relative_to(ROOT).as_posix() + '/') for n in archive.namelist()):
                raise FileExistsError('Experiment phase already archived')
        output.mkdir(parents=True, exist_ok=True)
        write(output / 'worker.json', {'worker_pid': os.getpid(), 'started_utc': datetime.now(timezone.utc).isoformat()})
    current = identity(ROOT, args.config, config, args.phase)
    if not args.execute: print(json.dumps(current, indent=2)); return
    approval = load(args.approval)
    if (not has_accepted_reviewer(approval) or approval.get('decision') not in ('approved', 'conditionally_approved')
            or approval.get('conditions_satisfied') is not True or approval.get('identity') != current):
        raise PermissionError('Exact independent cached-head approval required')
    write(output / 'identity.json', current); write(output / 'approval.json', approval)
    sources = {**current['code_sha256'], **current['source_identity']['code_sha256'],
               args.config.resolve().relative_to(ROOT).as_posix(): current['config_sha256'],
               config['source_plan']['path']: config['source_plan']['sha256']}
    with zipfile.ZipFile(output / 'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, expected in sources.items():
            content = (ROOT / name).read_bytes()
            if hashlib.sha256(content).hexdigest() != expected: raise ValueError('CPU head source changed')
            archive.writestr(name, content)
    execute(ROOT, config, args.phase, output)


if __name__ == '__main__': main()

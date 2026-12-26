"""One reviewed CPU sklearn C search on actual immutable raw DINO-B features.

This thin orchestration reuses the existing weighting and metric functions.
It neither changes the encoder nor manufactures a model bundle or L2 metadata.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ml.agrivision_ml.review import has_accepted_reviewer

from scripts.cache_public_backbone import CODE as ENCODER_CODE, confined, load, row_identity, sha, write

CODE = tuple(dict.fromkeys(('scripts/fit_raw_backbone_head.py', 'ml/agrivision_ml/teacher_features.py', 'ml/agrivision_ml/training_support.py',
    'ml/agrivision_ml/linear_probe.py', *ENCODER_CODE)))
from ml.agrivision_ml.training_support import require_training_support, require_index_support

C_VALUES = [.1, 1., 10., 100., 1000.]
FIELD_LABELS = ['tomato_bacterial_spot', 'tomato_early_blight', 'tomato_late_blight',
                'tomato_leaf_mold', 'tomato_septoria_leaf_spot', 'tomato_yellow_leaf_curl', 'tomato_mosaic', 'healthy']


def source_rows(root, config):
    from scripts.cache_public_backbone import rows_for_config
    producer = load(confined(root, config['producer_config']))
    rows = rows_for_config(root, producer)
    if producer["labels"] != config["source_plan"]["labels"]:
        raise ValueError("Producer labels differ from frozen head plan")
    require_training_support(rows, config["source_plan"]["labels"], context="raw source train rows")
    with confined(root, producer['sources']).open(encoding='utf-8-sig', newline='') as stream:
        sources = {tuple(row_identity(row)): row for row in csv.DictReader(stream)}
    return producer, [dict(row, source=sources[tuple(row_identity(row))]['source'],
                           role=sources[tuple(row_identity(row))]['role']) for row in rows]


def read_cache(root, config):
    import hashlib
    from ml.agrivision_ml.teacher_features import feature_inputs
    producer, rows = source_rows(root, config)
    require_training_support(rows, config["source_plan"]["labels"], context="raw cache train rows")
    receipt = load(confined(root, config['producer_receipt']))
    if (receipt.get('feature_normalization') != 'raw_final_affine_input' or receipt.get('feature_dimension') != 768
            or receipt.get('encoder_bitwise_unchanged') is not True or receipt.get('no_dummy_bundle') is not True
            or receipt.get('no_classifier_logits_or_fit') is not True
            or receipt.get('features_sha256') != config['inputs'][config['features']]
            or receipt.get('pretrained_source_sha256') != producer['inputs'][producer['weights']]
            or receipt['identity']['config_sha256'] != config['inputs'][config['producer_config']]
            or receipt['identity']['labels'] != config['source_plan']['labels']
            or producer['labels'] != config['source_plan']['labels']
            or producer['counts'] != config['source_plan']['counts']
            or producer['sources'] != config['source_plan']['source_metadata']['path']
            or producer['inputs'][producer['sources']] != config['source_plan']['source_metadata']['sha256']
            or producer['inputs'][producer['manifest']] != config['source_plan']['manifest_sha256']):
        raise ValueError('Raw producer/cache/class/preprocessing identity changed')
    row_digest = hashlib.sha256(json.dumps([row_identity(row) for row in rows], separators=(',', ':')).encode()).hexdigest()
    if receipt['identity']['row_identity_sha256'] != row_digest:
        raise ValueError('Raw archive member/ROI row identity differs')
    data = feature_inputs(confined(root, config['features']), rows, producer['labels'], normalize_l2=False)
    if any(data[split+'_x'].shape[1] != 768 or str(data[split+'_x'].dtype) != 'float32' for split in ('train', 'val')):
        raise ValueError('Raw head requires actual float32 x768 arrays without rescaling')
    return producer, rows, data, receipt


def identity(root, path, config):
    from importlib.metadata import version
    if (config.get('c_values') != C_VALUES or config.get('threads') != 2
            or config.get('max_iter') != 2000 or config.get('tol') != 1e-4 or config.get('seed') != 42
            or config.get('resources') != {'seconds': 600, 'max_rss_bytes': 4294967296}
            or config['source_plan'].get('selection_metric') != 'field_supported_macro_f1'
            or config['source_plan'].get('selection_field_labels') != FIELD_LABELS
            or config['source_plan'].get('source_f1_floors') != {'plantvillage-tomato-color': .9661778241952559}):
        raise ValueError('Exact reviewed raw5C/CPU2/600s4GiB/field8+PVfloor protocol required')
    required = {config['producer_config'], config['producer_receipt'], config['features'], config['method_review'],
                config['proposal'], config['student_result']}
    if not required <= config['inputs'].keys():
        raise ValueError('All real producer/features/method/baseline artifacts must be directly pinned')
    for name, expected in config['inputs'].items():
        if sha(confined(root, name)) != expected:
            raise ValueError('Raw CPU head input changed: '+name)
    producer, rows, _data, receipt = read_cache(root, config)
    if not confined(root, config['output']).is_relative_to(root/'artifacts/experiments'):
        raise ValueError('Raw head output must be an isolated experiment')
    return {'scope': 'raw_public_DINO_B_single_CPU5C_head_fit', 'config_sha256': sha(path),
        'code_sha256': {name: sha(root/name) for name in CODE}, 'input_sha256': config['inputs'],
        'counts': producer['counts'], 'labels': producer['labels'], 'feature_normalization': 'raw_final_affine_input',
        'producer_encoder_state_sha256': receipt['encoder_state_sha256'],
        'validation_rows': sum(row['split'] == 'val' for row in rows),
        'packages': {name: version(name) for name in ('numpy', 'scikit-learn', 'torch', 'scipy')},
        'executable': str(Path(sys.executable).resolve())}


def fit_candidates(plan, rows, data, *, c_values, max_iter, tol, seed, deadline, on_candidate=None):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from ml.agrivision_ml.linear_probe import linear_weights
    from ml.agrivision_ml.teacher_features import sample_weights, selection_score, validation_metrics

    require_training_support(rows, plan['labels'], context='raw fit final train rows')
    require_index_support(data['train_y'], len(plan['labels']), context='raw fit effective targets')
    labels = plan['labels'];selected = [row for row in rows if row['split'] == 'val']
    weights, sampling = sample_weights(plan, rows, labels)
    weights = np.asarray(weights);weights *= len(weights)/weights.sum()
    candidates, best = [], None
    for strength in c_values:
        if time.monotonic() >= deadline:
            raise TimeoutError('Raw CPU Csearch deadline exceeded')
        classifier = LogisticRegression(C=strength, max_iter=max_iter, tol=tol, random_state=seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            classifier.fit(data['train_x'], data['train_y'], sample_weight=weights)
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        if not np.array_equal(classifier.classes_, np.arange(len(labels))):
            raise ValueError('Raw classifier classes differ from fixed label coordinates')
        weight, bias = linear_weights(classifier)
        predicted = classifier.predict(data['val_x'])
        logits = data['val_x']@weight.T+bias
        parity = np.array_equal(predicted, logits.argmax(1))
        metrics = validation_metrics(selected, data['val_y'], logits.argmax(1), labels)
        score = selection_score(plan, metrics)
        eligible = converged and parity and score >= 0
        candidate = {'C': strength, 'converged': converged, 'iterations': classifier.n_iter_.tolist(),
            'FP32_prediction_parity': parity, 'eligible': eligible, 'selection_score': score,
            'validation_by_source': metrics,
            'raw_field_score_before_floor': selection_score({**plan, 'source_f1_floors': {}}, metrics)}
        candidates.append(candidate)
        if on_candidate is not None:
            on_candidate(candidates)
        if eligible and (best is None or score > best['candidate']['selection_score']):
            best = {'candidate': candidate, 'weight': weight, 'bias': bias, 'val_logits': logits}
    return candidates, best, sampling


def execute(root, config, current, output):
    import numpy as np
    from ml.agrivision_ml.teacher_features import validation_metrics, selection_score
    producer, rows, data, receipt = read_cache(root, config)
    def save_progress(candidates):
        temporary = output/'search.partial.json'
        temporary.write_text(json.dumps(candidates, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        os.replace(temporary, output/'search.json')
    candidates, best, sampling = fit_candidates(config['source_plan'], rows, data,
        c_values=config['c_values'], max_iter=config['max_iter'], tol=config['tol'], seed=config['seed'],
        deadline=time.monotonic()+config['resources']['seconds']-15, on_candidate=save_progress)
    if best is None:
        write(output/'result.json', {'status': 'no_eligible_candidate', 'candidates': candidates,
                                     'head_exported': False, 'development_only': True, 'final_test_evaluated': False})
        return
    with (output/'head.npz').open('xb') as stream:
        np.savez_compressed(stream, weight=best['weight'], bias=best['bias'])
    with np.load(output/'head.npz', allow_pickle=False) as saved:
        logits = data['val_x']@saved['weight'].T+saved['bias']
        if not np.array_equal(logits, best['val_logits']):
            raise ValueError('Published raw FP32 head changed logits')
    actual = validation_metrics([row for row in rows if row['split'] == 'val'], data['val_y'], logits.argmax(1), producer['labels'])
    if actual != best['candidate']['validation_by_source'] or selection_score(config['source_plan'], actual) < 0:
        raise ValueError('Published raw FP32 head failed selected metrics/floor parity')
    with (output/'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, train_logits=data['train_x']@best['weight'].T+best['bias'],
            val_logits=logits, train_y=data['train_y'], val_y=data['val_y'],
            train_sha256=data['train_sha256'], val_sha256=data['val_sha256'])
    metadata = {'labels': producer['labels'], 'manifest_sha256': producer['inputs'][producer['manifest']],
        'architecture': 'dinov2_vitb14_reg4', 'feature_layer': 'head', 'feature_dimension': 768,
        'feature_normalization': 'raw_final_affine_input', 'feature_cache_sha256': config['inputs'][config['features']],
        'producer_receipt_sha256': config['inputs'][config['producer_receipt']],
        'encoder_state_sha256': receipt['encoder_state_sha256'], 'pretrained_weights_sha256': producer['inputs'][producer['weights']],
        'input_size': 224, 'resize': 'letterbox', 'image_normalization': 'imagenet',
        'development_only': True, 'validated': False, 'field_verified': False, 'standard_bundle_exported': False}
    write(output/'metadata.json', metadata)
    score = best['candidate']['selection_score']
    write(output/'result.json', {'status': 'raw_development_head_fitted', 'selected': best['candidate'],
        'head_sha256': sha(output/'head.npz'), 'metadata_sha256': sha(output/'metadata.json'),
        'sampling': sampling, 'sampling_implementation': 'existing analytic sample weights; no resampling',
        'encoder_updates': 0, 'image_pixels_read': 0, 'CPU_threads': 2,
        'beats_current_WarmTiny': score > .6209083357738543, 'meets_KD_teacher_margin': score >= .6409083357738543,
        'development_only': True, 'final_test_evaluated': False, 'standard_bundle_exported': False,
        'source_identity': current})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args();path = confined(ROOT, str(args.config));config = load(path)
    if not args.execute:
        print(json.dumps(identity(ROOT, path, config), indent=2));return
    process = confined(ROOT, config['process_receipt']);process.parent.mkdir(parents=True, exist_ok=True)
    if not process.is_relative_to(ROOT/'docs/local') or process.suffix != '.json':
        raise ValueError('Raw CPU head PID receipt belongs in docs/local')
    write(process, {'worker_pid': os.getpid(), 'status': 'preflight'})
    os.environ.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
    current = identity(ROOT, path, config);approval = load(confined(ROOT, str(args.approval))) if args.approval else {}
    if (not has_accepted_reviewer(approval) or approval.get('conditions_satisfied') is not True
            or approval.get('decision') not in {'approved', 'conditionally_approved'} or approval.get('identity') != current):
        raise PermissionError('Exact independent raw CPU head approval required')
    output = confined(ROOT, config['output'])
    if output.exists():
        raise FileExistsError('Raw head experiment cannot overwrite an existing run')
    with zipfile.ZipFile(ROOT/'artifacts/history.zip') as archive:
        prefix = output.relative_to(ROOT).as_posix()
        if any(name.rstrip('/') == prefix or name.startswith(prefix+'/') for name in archive.namelist()):
            raise FileExistsError('Raw head experiment name already archived')
    output.mkdir(parents=True);write(output/'identity.json', current);write(output/'approval.json', approval)
    with zipfile.ZipFile(output/'source.zip', 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, expected in {**current['code_sha256'], path.relative_to(ROOT).as_posix():current['config_sha256']}.items():
            content = (ROOT/name).read_bytes()
            if sha(ROOT/name) != expected:
                raise ValueError('Raw head source changed after approval')
            archive.writestr(name, content)
    execute(ROOT, config, current, output)
    process.write_text(json.dumps({'worker_pid': os.getpid(), 'status': 'completed'})+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

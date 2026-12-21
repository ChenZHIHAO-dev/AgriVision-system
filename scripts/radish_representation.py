"""SHA-bound train/val frozen-representation comparison. Defaults to metadata plan."""
from __future__ import annotations

import time
STARTED = time.monotonic()

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/experiments/radish-representation-20261212.json'
CODE = ['scripts/radish_representation.py', 'scripts/radish_development.py',
        'ml/agrivision_ml/linear_probe.py', 'ml/agrivision_ml/model.py',
        'ml/agrivision_ml/train.py', 'ml/agrivision_ml/augmentation.py',
        'ml/agrivision_ml/sampling.py', 'ml/agrivision_ml/inference.py',
        'ml/agrivision_ml/__init__.py', 'ml/agrivision_ml/preprocessing/images.py']


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    temporary = Path(path).with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temporary.replace(path)


def identity():
    config = load(CONFIG)
    for relative, expected in config['inputs'].items():
        if sha(ROOT / relative) != expected:
            raise ValueError('Input changed: ' + relative)
    for spec in config['pretrained'].values():
        if sha(ROOT / spec['path']) != spec['sha256']:
            raise ValueError('Official initialization changed')
    return {'config_sha256': sha(CONFIG), 'inputs': config['inputs'],
            'pretrained': config['pretrained'], 'code': {p: sha(ROOT / p) for p in CODE},
            'packages': {p: importlib.metadata.version(p) for p in
                         ['torch', 'torchvision', 'timm', 'numpy', 'Pillow', 'scikit-learn']}}


def require_approval(receipt, current):
    if receipt.get('decision') != 'approved' or receipt.get('execution_identity') != current:
        raise PermissionError('Exact independent execution approval required')


def output_path(config):
    path = (ROOT / config['output']).resolve()
    if not path.is_relative_to((ROOT / 'artifacts/experiments/disease_classification/radish').resolve()):
        raise ValueError('Output outside radish development experiments')
    return path


def unused_run(path):
    if path.exists():
        raise FileExistsError(path)
    relative = path.relative_to(ROOT).as_posix()
    with zipfile.ZipFile(ROOT / 'artifacts/history.zip') as archive:
        if any(n.startswith(relative + '/') or path.name in Path(n).parts for n in archive.namelist()):
            raise FileExistsError('Experiment ID exists in history')


def verify_export(arm, rows, labels):
    import numpy as np
    from ml.agrivision_ml.inference import Predictor

    selected = [r for r in rows if r['split'] == 'val']
    indices = [i for label in labels for i in
               [j for j, row in enumerate(selected) if row['label'] == label][:2]]
    predictor = Predictor(arm/'bundle', device='cpu')
    with np.load(arm/'features.npz', allow_pickle=False) as data:
        features = data['val_x'][indices]
    state = predictor.model.head if hasattr(predictor.model, 'head') else predictor.model.classifier[-1]
    weights, bias = state.weight.detach().numpy(), state.bias.detach().numpy()
    logits = features @ weights.T + bias
    scores = np.exp(logits-logits.max(1, keepdims=True))
    scores /= scores.sum(1, keepdims=True)
    checks = []
    for index, expected in zip(indices, scores):
        row = selected[index]
        actual = predictor.predict(ROOT/row['path'])
        same = actual[0]['id'] == labels[int(expected.argmax())]
        difference = max(abs(candidate['score']-float(expected[labels.index(candidate['id'])])) for candidate in actual)
        checks.append({'path':row['path'], 'sha256':row['sha256'], 'label':row['label'],
                       'same_top1':same, 'maximum_top3_probability_difference':difference})
    write(arm/'export-check.json', {'checks':checks, 'tolerance':0.0002,
        'scope':'Eight fixed val images, CPU reloaded whole bundle versus saved FP32 CUDA backbone features. No quality estimate.'})
    if not all(c['same_top1'] and c['maximum_top3_probability_difference'] <= .0002 for c in checks):
        raise ValueError('CPU bundle export consistency failed')


def worker(config, output, deadline):
    import csv
    import shutil
    import numpy as np
    from PIL import Image
    import torch
    from ml.agrivision_ml import linear_probe as probe
    from ml.agrivision_ml.model import build_model
    from ml.agrivision_ml.train import Images
    from scripts.radish_development import audit_allowlist, read_csv

    recipe, resource = config['recipe'], config['resources']
    torch.set_num_threads(resource['cpu_threads'])
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    precision = probe.backend_precision()
    if precision != {'cudnn_allow_tf32':False, 'matmul_allow_tf32':False, 'float32_matmul_precision':'highest'}:
        raise RuntimeError('Explicit full FP32 backend policy not applied')
    write(output/'precision-state.json', precision)
    torch.manual_seed(recipe['seed'])
    np.random.seed(recipe['seed'])
    Image.MAX_IMAGE_PIXELS = 25000000
    warnings.simplefilter('error', Image.DecompressionBombWarning)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no implicit fallback')
    if torch.cuda.mem_get_info()[0] < resource['gpu_free_start_bytes'] or shutil.disk_usage(ROOT).free < resource['disk_min_bytes']:
        raise RuntimeError('Insufficient free GPU/disk')
    labels = list(load(ROOT / 'data/radish/prepared/labels.json')['labels'])
    rows, audit = audit_allowlist(ROOT, read_csv(ROOT / 'data/radish/prepared/manifest.csv'),
        [*read_csv(ROOT / 'data/radish/prepared/sources.csv'), *read_csv(ROOT / 'data/radish/prepared/unsupported-mosaic-sources.csv')],
        read_csv(ROOT / 'data/radish/prepared/unsupported-mosaic.csv'),
        load(ROOT / 'data/radish/review/visual-groups.json')['records'], labels,
        expected_counts=config['expected_counts'])
    write(output / 'data-audit.json', audit)
    manifest = output / 'manifest.csv'
    with manifest.open('x', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    selected = []
    for label in labels:
        selected.extend(sorted((r for r in rows if r['split'] == 'train' and r['label'] == label),
                               key=lambda r: r['sha256'])[:resource['profile_train_images_per_class']])
    profiles = {}
    for architecture in config['architecture_order']:
        torch.manual_seed(recipe['seed'])
        tick = time.monotonic()
        model = build_model(architecture, len(labels), pretrained=True, input_size=recipe['input_size'],
                            pretrained_weights=ROOT / config['pretrained'][architecture]['path']).eval().requires_grad_(False).cuda()
        probe.replace_head(model, architecture, torch.nn.Identity())
        init_seconds = time.monotonic() - tick
        torch.cuda.reset_peak_memory_stats()
        synthetic = torch.zeros(recipe['batch_size'], 3, recipe['input_size'], recipe['input_size'], device='cuda')
        with torch.inference_mode():
            for _ in range(resource['warmup_synthetic_batches']):
                model(synthetic)
            torch.cuda.synchronize()
            dataset = Images(ROOT, selected, labels, recipe['input_size'], False, resize='letterbox')
            timings = []
            for batch in range(resource['steady_real_batches']):
                tick = time.monotonic()
                images = torch.stack([dataset[batch * recipe['batch_size'] + j][0] for j in range(recipe['batch_size'])])
                values = model(images.cuda()).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite profile features')
                torch.cuda.synchronize()
                timings.append(time.monotonic() - tick)
                limits = resource['cuda_limits']
                if (torch.cuda.max_memory_allocated() > limits[0] or torch.cuda.max_memory_reserved() > limits[1]
                        or torch.cuda.mem_get_info()[0] < limits[2]):
                    raise RuntimeError('CUDA profile memory limit exceeded')
        profiles[architecture] = {'init_seconds': init_seconds, 'steady_real_batch_seconds': timings,
                                  'peak_allocated': torch.cuda.max_memory_allocated(), 'peak_reserved': torch.cuda.max_memory_reserved()}
        write(output / 'profiles.json', profiles)
        del model, synthetic, images, values
        gc.collect()
        torch.cuda.empty_cache()
    forecast = sum(math.ceil(len(rows) / recipe['batch_size']) * max(p['steady_real_batch_seconds'])
                   * resource['projection_factor'] + 2 * p['init_seconds'] for p in profiles.values())
    forecast += resource['cpu_fit_and_export_reserve_seconds'] + resource['io_reserve_seconds']
    write(output / 'resource-projection.json', {'seconds': forecast, 'remaining': deadline - time.monotonic()})
    if forecast >= deadline - time.monotonic():
        raise RuntimeError('Paired projection exceeds remaining hard budget; stop both arms')
    results = []
    for architecture in config['architecture_order']:
        arm = output / architecture
        arm.mkdir()
        args = SimpleNamespace(**{k: recipe[k] for k in ['input_size', 'views', 'augmentation', 'sample_weighting',
            'c_values', 'seed', 'batch_size', 'threads', 'development_only', 'require_all_converged', 'threshold', 'margin']},
            data_root=ROOT, manifest=manifest, labels=ROOT/'data/radish/prepared/labels.json', output=arm,
            architecture=architecture, pretrained_weights=ROOT/config['pretrained'][architecture]['path'],
            device='cuda', deadline=deadline, cuda_limits=tuple(resource['cuda_limits']))
        torch.cuda.reset_peak_memory_stats()
        metadata = probe.run(args)
        verify_export(arm, rows, labels)
        result = load(arm / 'probe-result.json')
        results.append({'architecture': architecture, 'validation': result['validation'],
                        'selected_C': result['selected_C'], 'bundle': str((arm/'bundle').relative_to(ROOT)),
                        'weights_sha256': sha(arm/'bundle/weights.pt'), 'metadata_sha256': sha(arm/'bundle/metadata.json'),
                        'development_only': metadata['development_only']})
        write(output / 'partial-results.json', results)
        gc.collect()
        torch.cuda.empty_cache()
    winner = max(results, key=lambda r: r['validation']['macro_f1'])
    write(output / 'result.json', {'status': 'completed_development_pair', 'arms': results,
          'winner_by_val_only': winner['architecture'], 'display_rule': {k: recipe[k] for k in ['threshold', 'margin', 'temperature']},
          'independent_field_validation': False, 'unknown_rejection_validated': False,
          'final_or_unsupported_images_decoded': 0, 'elapsed': time.monotonic()-STARTED})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--conditions', type=Path)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--deadline', type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    config, current = load(CONFIG), identity()
    resource = config['resources']
    if resource.get('prior_charged_seconds', 0) + resource['hard_parent_seconds'] > resource.get('lifetime_seconds', resource['hard_parent_seconds']):
        raise ValueError('Lifetime experiment budget exceeded')
    output = output_path(config)
    if not args.execute and not args.worker:
        unused_run(output)
        print(json.dumps({'execution_identity': current, 'config': config, 'executed': False}, indent=2))
        return
    require_approval(load(args.conditions), current)
    if args.worker:
        worker(config, output, args.deadline)
        return
    unused_run(output)
    output.mkdir(parents=True)
    write(output/'identity.json', current)
    deadline = STARTED + config['resources']['hard_parent_seconds']
    start = time.monotonic()
    try:
        with (output/'execution.log').open('w', encoding='utf8') as log:
            process = subprocess.run([sys.executable, '-m', 'scripts.radish_representation', '--worker',
                '--conditions', str(args.conditions.resolve()), '--deadline', str(deadline)], cwd=ROOT,
                stdout=log, stderr=subprocess.STDOUT, timeout=max(1, deadline-time.monotonic()-5), check=False,
                env={**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'})
        if process.returncode:
            raise RuntimeError('Worker failed; inspect execution.log')
        print(json.dumps(load(output/'result.json')))
    except BaseException as error:
        write(output/'failure.json', {'error': repr(error), 'elapsed_total':time.monotonic()-STARTED})
        raise
    finally:
        write(output/'process-receipt.json', {'parent_total_elapsed':time.monotonic()-STARTED,
            'supervised_seconds':time.monotonic()-start, 'hard_seconds':config['resources']['hard_parent_seconds'],
            'no_retry':True, 'no_production_changes':True})


if __name__ == '__main__':
    main()

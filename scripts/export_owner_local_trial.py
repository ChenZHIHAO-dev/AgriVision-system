"""Export independently reviewed loopback-owner trials; never activate a model.

Scientific acceptance remains false. The ordinary API rejects this release stage;
the separate owner-local context supplies functional-test eligibility only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / 'services/api'):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
from ml.agrivision_ml.review import has_accepted_reviewer

FLAGS = {'release_stage': 'owner_local_trial', 'experimental': True,
         'validated': False, 'field_verified': False, 'quality_gate_passed': False,
         'internal_acceptance_passed': False, 'development_only': False,
         'development_ready': True}
CODE = ('scripts/export_owner_local_trial.py', 'ml/agrivision_ml/review.py', 'services/api/app/owner_trial.py',
        'ml/agrivision_ml/internal_preview.py', 'scripts/Invoke-BoundedWorker.ps1')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def confined(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Only explicit repository-relative paths are accepted')
    candidate = root / path
    for parent in (candidate, *candidate.parents):
        if parent == root.parent:
            break
        if parent.is_symlink() or (hasattr(parent, 'is_junction') and parent.is_junction()):
            raise ValueError('Trial inputs and outputs cannot use links or junctions')
    result = candidate.resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError('Trial path escapes repository')
    return result


def plan(root, config):
    from app.owner_trial import runtime_sha256
    from ml.agrivision_ml.internal_preview import preview_ood_files

    output = confined(root, config['output'])
    runtime = confined(root, config['isolated_runtime'])
    if (not output.is_relative_to(root / 'docs/local') or not runtime.is_relative_to(root / 'docs/local')
            or output == runtime or output.is_relative_to(runtime) or runtime.is_relative_to(output)):
        raise ValueError('Models and runtime must be distinct isolated docs/local descendants')
    if set(config['trials']) != {'crop-identification', 'maize', 'tomato', 'cucumber'}:
        raise ValueError('The exact four locked trial bundles are required')
    if set(config.get('references', {})) - {'wheat', 'peanut'}:
        raise ValueError('Only declared unchanged existing experts may be copied')
    records = {}
    for name, spec in config['trials'].items():
        source = confined(root, spec['source'])
        metadata_file, weights_file = source / 'metadata.json', source / 'weights.pt'
        metadata = read(metadata_file)
        weights_sha = sha(weights_file)
        if (metadata.get('development_only') is not True or metadata.get('validated') is True
                or metadata.get('field_verified') is True or metadata.get('release_stage') == 'owner_local_trial'
                or metadata.get('weights_sha256') != weights_sha
                or not isinstance(metadata.get('labels'), list) or len(metadata['labels']) < 2
                or len(set(metadata['labels'])) != len(metadata['labels'])):
            raise ValueError('Only an exact immutable, unverified development source is admissible')
        if name == 'crop-identification':
            if metadata.get('task') != 'crop_identification' or len(metadata['labels']) != 24:
                raise ValueError('The locked crop24 source is required')
        elif metadata.get('crop') != name:
            raise ValueError('Disease trial identity differs')
        ood = metadata.get('ood')
        if (not isinstance(ood, dict) or ood.get('calibrated') is not True
                or ood.get('calibration_split') != 'val' or ood.get('model_weights_sha256') != weights_sha):
            raise ValueError('A real val-calibrated OOD policy bound to these weights is required')
        final_path = confined(root, spec['final_report'])
        final_sha = sha(final_path)
        if final_sha != metadata.get('ood_attachment', {}).get('final_report_sha256'):
            raise ValueError('The attached scientific failure report differs')
        final_report = read(final_path)
        if (final_report.get('method_count') != 1 or final_report.get('final_used_for_selection') is not False
                or final_report.get('method') != ood.get('method')
                or final_report.get('locked_threshold') != ood.get('threshold')):
            raise ValueError('Only a completed locked single-method final report is accepted')
        sidecars = preview_ood_files(source, metadata, weights_sha)
        reserved = {'owner-trial-report.json', 'owner-trial-approval.json', 'source-metadata.json', 'ood-final-report.json'}
        if set(sidecars) & reserved:
            raise ValueError('OOD sidecar collides with trial evidence')
        derived = {**metadata, **FLAGS, 'version': metadata['version'] + '-owner-local-trial'}
        report = {'schema_version': 1, 'scope': 'owner_local_trial_loadability_only',
                  'bundle_id': name, 'trial_version': derived['version'],
                  'source_metadata': {'file': 'source-metadata.json', 'sha256': sha(metadata_file)},
                  'source_weights_sha256': weights_sha, 'runtime_sha256': runtime_sha256(derived),
                  'ood_final_report': {'file': 'ood-final-report.json', 'sha256': final_sha},
                  'quality_gate_passed': False, 'internal_acceptance_passed': False,
                  'scientific_acceptance_passed': False, 'purpose': 'owner_local_manual_functional_validation'}
        records[name] = {'metadata': derived, 'report': report, 'sidecars': sidecars,
                         'report_sha256': hashlib.sha256(encoded(report)).hexdigest(),
                         'source': source, 'weights_sha256': weights_sha, 'final_report': final_path}
    return records


def identity(root, config_path, config):
    if config.get('schema_version') != 1:
        raise ValueError('Explicit export schema required')
    pins = config['inputs']
    for path, expected in pins.items():
        if sha(confined(root, path)) != expected:
            raise ValueError('Trial input changed: ' + path)
    required = set()
    for spec in config['trials'].values():
        required.update((spec['source'] + '/metadata.json', spec['source'] + '/weights.pt', spec['final_report']))
        meta = read(confined(root, spec['source'] + '/metadata.json'))
        if meta.get('ood', {}).get('index_file'):
            required.add(spec['source'] + '/' + meta['ood']['index_file'])
    for source in config.get('references', {}).values():
        required.update((source + '/metadata.json', source + '/weights.pt'))
        meta = read(confined(root, source + '/metadata.json'))
        if meta.get('ood', {}).get('index_file'):
            required.add(source + '/' + meta['ood']['index_file'])
    if not required <= pins.keys():
        raise ValueError('Every original model, index and failure report must be pinned')
    records = plan(root, config)
    return {'scope': 'owner_local_trial_export', 'config_sha256': sha(config_path),
            'code_sha256': {p: sha(root / p) for p in CODE}, 'input_sha256': pins,
            'trial_bindings': {name: {'report_sha256': value['report_sha256'],
                 'runtime_sha256': value['report']['runtime_sha256'], 'weights_sha256': value['weights_sha256']}
                 for name, value in records.items()},
            'output': config['output'], 'isolated_runtime': config['isolated_runtime'],
            'quality_gates_passed': False, 'deployment_activation': False,
            'resources': config['resources']}


def export(root, config, approval, approval_path, guard=lambda: None):
    records = plan(root, config)
    output = confined(root, config['output'])
    if output.exists():
        raise FileExistsError('Fresh owner-local model directory required')
    history = root / 'artifacts/history.zip'
    if history.exists():
        with zipfile.ZipFile(history) as archive:
            prefix = output.relative_to(root).as_posix()
            if any(n.rstrip('/') == prefix or n.startswith(prefix + '/') for n in archive.namelist()):
                raise FileExistsError('This trial identity was already archived')
    output.mkdir(parents=True)
    result = {'trials': {}, 'references': {}, 'quality_gates_passed': False, 'deployment_activation': False}
    for name, record in records.items():
        guard()
        source, target = record['source'], output / name
        target.mkdir()
        for filename in ('weights.pt', 'source-metadata.json'):
            original = source / ('metadata.json' if filename == 'source-metadata.json' else filename)
            shutil.copyfile(original, target / filename)
        shutil.copyfile(record['final_report'], target / 'ood-final-report.json')
        for relative, item in record['sidecars'].items():
            dest = target / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item['path'], dest)
            if sha(dest) != item['sha256']:
                raise ValueError('Copied OOD index differs')
        report_file = target / 'owner-trial-report.json'
        report_file.write_bytes(encoded(record['report']))
        shutil.copyfile(approval_path, target / 'owner-trial-approval.json')
        metadata = dict(record['metadata'])
        metadata['owner_local_trial'] = {'schema_version': 1, 'scope': 'loopback_admin_functional_trial',
              'report': {'file': report_file.name, 'sha256': record['report_sha256']},
              'review': {'file': 'owner-trial-approval.json', 'sha256': sha(target / 'owner-trial-approval.json')}}
        binding = approval['identity']['trial_bindings'][name]
        if (sha(target / 'weights.pt') != binding['weights_sha256']
                or sha(report_file) != binding['report_sha256']
                or sha(target / 'source-metadata.json') != record['report']['source_metadata']['sha256']
                or sha(target / 'ood-final-report.json') != record['report']['ood_final_report']['sha256']):
            raise ValueError('Export does not reproduce exact independent trial binding')
        (target / 'metadata.json').write_bytes(encoded(metadata))
        result['trials'][name] = {'weights_sha256': sha(target / 'weights.pt'),
                                  'metadata_sha256': sha(target / 'metadata.json'), 'report_sha256': sha(report_file)}
    for name, source_relative in config.get('references', {}).items():
        guard()
        source, target = confined(root, source_relative), output / name
        metadata = read(source / 'metadata.json')
        if metadata.get('release_stage') == 'owner_local_trial' or metadata.get('development_only'):
            raise ValueError('Reference must be an unchanged existing ordinary model')
        target.mkdir()
        for filename in ('weights.pt', 'metadata.json'):
            shutil.copyfile(source / filename, target / filename)
            if sha(source / filename) != sha(target / filename):
                raise ValueError('Reference model bytes changed')
        from ml.agrivision_ml.internal_preview import preview_ood_files
        for relative, item in preview_ood_files(source, metadata, sha(source / 'weights.pt')).items():
            dest = target / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item['path'], dest)
        result['references'][name] = {'source': source_relative, 'metadata_unchanged': True,
                                    'weights_sha256': sha(target / 'weights.pt')}
    (output / 'export-result.json').write_bytes(encoded(result))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--approval', type=Path)
    args = parser.parse_args()
    path = confined(ROOT, str(args.config))
    config = read(path)
    if not args.execute:
        print(json.dumps(identity(ROOT, path, config), indent=2))
        return
    receipt = confined(ROOT, config['process_receipt'])
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with receipt.open('xb') as stream:
        stream.write(encoded({'worker_pid': os.getpid(), 'status': 'preflight'}))
    started = time.monotonic()
    from scripts.audit_training_overlap import peak_resident_bytes
    def guard():
        if time.monotonic()-started > config['resources']['wall_seconds'] or peak_resident_bytes() > config['resources']['max_rss_bytes']:
            raise RuntimeError('Trial export resource limit exceeded')
    try:
        current = identity(ROOT, path, config)
        approval_path = confined(ROOT, str(args.approval))
        approval = read(approval_path)
        if (not has_accepted_reviewer(approval) or not approval.get('conditions_satisfied')
                or approval.get('decision') not in ('approved', 'conditionally_approved') or approval.get('identity') != current):
            raise PermissionError('Exact independent trial export review required')
        export(ROOT, config, approval, approval_path, guard)
        output = confined(ROOT, config['output'])
        with zipfile.ZipFile(output / 'source.zip', 'x', zipfile.ZIP_DEFLATED) as snapshot:
            for name, expected in current['code_sha256'].items():
                if sha(ROOT / name) != expected:
                    raise ValueError('Exporter source changed during execution')
                snapshot.write(ROOT / name, name)
            snapshot.write(path, path.relative_to(ROOT).as_posix())
        shutil.copyfile(approval_path, output / 'export-approval.json')
        guard()
        receipt.write_bytes(encoded({'worker_pid': os.getpid(), 'status': 'complete',
                                    'elapsed_seconds': time.monotonic()-started, 'peak_rss_bytes': peak_resident_bytes(),
                                    'deployment_activation': False, 'scientific_gates_passed': False}))
    except BaseException as error:
        receipt.write_bytes(encoded({'worker_pid': os.getpid(), 'status': 'failed', 'error': str(error)}))
        raise


if __name__ == '__main__':
    main()

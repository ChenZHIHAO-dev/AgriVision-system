"""Inspect task paths and class support; optionally print a training plan without running it."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def project_path(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path escapes project: {value}')
    return path


def manifest_support(path):
    """Only read the small manifest, never image bytes or model predictions."""
    if path.suffix == '.json':
        rows = json.loads(path.read_text(encoding='utf-8-sig'))
    else:
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
    support = defaultdict(lambda: defaultdict(lambda: {'images': 0, 'groups': set()}))
    for row in rows:
        item = support[row['label']][row['split']]
        item['images'] += 1
        group = row.get('group', row.get('group_id'))
        if group:
            item['groups'].add(group)
    return {
        'images': len(rows),
        'splits': dict(Counter(row['split'] for row in rows)),
        'classes': {label: {split: {'images': v['images'], 'declared_groups': len(v['groups'])}
                            for split, v in sorted(splits.items())}
                    for label, splits in sorted(support.items())},
        'limit': 'Declared groups are not automatically verified plants. Augmented views are not new images/groups.',
    }


def describe(root, registry, task_id):
    spec = registry['tasks'][task_id]
    paths = {key: value for key, value in spec.items() if isinstance(value, str)
             and key in {'code', 'training_entrypoint', 'training_config', 'labels', 'sources', 'review',
                         'local_default_bundle', 'deployed_reference_bundle'}}
    result = {'id': task_id, **spec, 'missing_registered_paths': [value for value in paths.values()
              if not project_path(root, value).exists()], 'data_support': []}
    for workspace in spec['workspaces']:
        manifest = project_path(root, workspace['manifest'])
        item = dict(workspace)
        item['available'] = manifest.is_file()
        if item['available']:
            item.update(manifest_support(manifest))
        else:
            result['missing_registered_paths'].append(workspace['manifest'])
        result['data_support'].append(item)
    bundle_path = spec.get('local_default_bundle')
    if bundle_path:
        metadata = project_path(root, bundle_path) / 'metadata.json'
        if metadata.is_file():
            value = json.loads(metadata.read_text(encoding='utf-8-sig'))
            result['local_bundle_identity'] = {k: value.get(k) for k in
                ['architecture', 'version', 'labels', 'development_only', 'field_verified']}
    return result


def training_plan(root, registry, task_id, run_id):
    """Return explicit CLI arguments; no shell execution, directories or data writes."""
    spec = registry['tasks'][task_id]
    if spec['training_entrypoint'] != 'ml/agrivision_ml/train.py':
        raise ValueError('This task uses a dedicated recipe; inspect its registered entrypoint/configuration.')
    if not re.fullmatch(r'[a-z0-9][a-z0-9._-]{0,63}', run_id) or run_id in {'.', '..'}:
        raise ValueError('run-id must use 1-64 lowercase letters, digits, dots, underscores or hyphens')
    relative = registry['new_experiment_path'].format(task=spec['task'], crop=spec['crop'], run_id=run_id)
    output = project_path(root, relative)
    if output.exists():
        raise FileExistsError('Use a new experiment ID, not an existing output directory')
    archive = root / 'artifacts/history.zip'
    if archive.is_file():
        with zipfile.ZipFile(archive) as stream:
            if any(name == relative or name.startswith(relative.rstrip('/') + '/') for name in stream.namelist()):
                raise FileExistsError('Experiment ID already exists in history.zip')
    recipe = json.loads(project_path(root, spec['training_config']).read_text(encoding='utf-8-sig'))
    workspace = spec['workspaces'][0]
    command = [sys.executable, '-m', 'ml.agrivision_ml.train',
               '--data-root', str(project_path(root, workspace['data_root'])),
               '--manifest', str(project_path(root, workspace['manifest'])),
               '--labels', str(project_path(root, spec['labels'])), '--output', str(output),
               '--architecture', recipe['architecture_by_crop'][spec['crop']]]
    for option, value in recipe['arguments'].items():
        if isinstance(value, bool):
            if value:
                command.append('--' + option)
        else:
            command.extend(['--' + option, str(value)])
    return {'executed': False, 'output': relative, 'argv': command,
            'requires': recipe['before_running'], 'recipe': spec['training_config']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', help='For example disease/maize; omit to inspect all tasks.')
    parser.add_argument('--plan', metavar='RUN_ID', help='Print shared-classifier CLI arguments only; never start training.')
    parser.add_argument('--report', type=Path, help='Optional local JSON destination.')
    args = parser.parse_args(argv)
    registry = json.loads((ROOT / 'configs/models/workspaces.json').read_text(encoding='utf-8-sig'))
    if args.task and args.task not in registry['tasks']:
        parser.error('Unknown task; choose ' + ', '.join(registry['tasks']))
    if args.plan and not args.task:
        parser.error('--plan requires --task')
    selected = [args.task] if args.task else list(registry['tasks'])
    result = {'read_only': True, 'shared_code': registry['shared_code'],
              'tasks': [describe(ROOT, registry, task_id) for task_id in selected]}
    if args.plan:
        result['training_plan'] = training_plan(ROOT, registry, args.task, args.plan)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False))
    return int(any(item['missing_registered_paths'] for item in result['tasks']))


if __name__ == '__main__':
    raise SystemExit(main())

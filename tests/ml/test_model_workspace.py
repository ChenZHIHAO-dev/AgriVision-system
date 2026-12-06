"""Navigation and plans must never relocate datasets or launch training."""
import csv
import json
from pathlib import Path
import zipfile

import pytest

from scripts.model_workspace import describe, manifest_support, project_path, training_plan


def task_fixture(root):
    base = root / 'data/maize/prepared'
    base.mkdir(parents=True)
    rows = [
        {'path': 'not-opened.jpg', 'label': 'a', 'group': 'leaf-1', 'sha256': 'a', 'split': 'train'},
        {'path': 'also-not-opened.jpg', 'label': 'a', 'group': 'leaf-1', 'sha256': 'b', 'split': 'train'},
        {'path': 'held-out.jpg', 'label': 'b', 'group': 'leaf-2', 'sha256': 'c', 'split': 'val'},
    ]
    with (base / 'manifest.csv').open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (base / 'labels.json').write_text(json.dumps({'crop': 'maize', 'labels': {'a': 'A', 'b': 'B'}}))
    recipe = root / 'recipe.json'
    recipe.write_text(json.dumps({'architecture_by_crop': {'maize': 'convnext_tiny'},
        'arguments': {'sampling': 'class-group', 'class-weight-power': 0, 'development-only': True},
        'before_running': ['review original groups']}))
    return {'new_experiment_path': 'artifacts/experiments/{task}/{crop}/{run_id}', 'tasks': {'disease/maize': {
        'task': 'disease_classification', 'crop': 'maize', 'training_entrypoint': 'ml/agrivision_ml/train.py',
        'training_config': 'recipe.json', 'labels': 'data/maize/prepared/labels.json',
        'workspaces': [{'role': 'fixed', 'manifest': 'data/maize/prepared/manifest.csv', 'data_root': 'data/maize/prepared/images'}],
        'local_default_bundle': None}}}


def test_support_counts_frames_and_groups_separately_without_opening_images(tmp_path):
    registry = task_fixture(tmp_path)
    before = set(tmp_path.rglob('*'))
    support = manifest_support(tmp_path/'data/maize/prepared/manifest.csv')
    assert support['classes']['a']['train'] == {'images': 2, 'declared_groups': 1}
    assert support['classes']['b']['val'] == {'images': 1, 'declared_groups': 1}
    assert set(tmp_path.rglob('*')) == before
    # A nonexistent entrypoint is displayed as missing, not executed or created.
    result = describe(tmp_path, registry, 'disease/maize')
    assert result['missing_registered_paths'] == ['ml/agrivision_ml/train.py']


def test_plan_is_explicit_nonexecuting_and_cannot_overwrite_current_or_archived_run(tmp_path):
    registry = task_fixture(tmp_path)
    before = set(tmp_path.rglob('*'))
    result = training_plan(tmp_path, registry, 'disease/maize', 'v2-balanced-001')
    assert result['executed'] is False
    assert '--sampling' in result['argv'] and 'class-group' in result['argv']
    assert '--development-only' in result['argv']
    assert set(tmp_path.rglob('*')) == before
    output = tmp_path/result['output']
    output.mkdir(parents=True)
    with pytest.raises(FileExistsError):
        training_plan(tmp_path, registry, 'disease/maize', 'v2-balanced-001')
    output.rmdir()
    with zipfile.ZipFile(tmp_path/'artifacts/history.zip', 'w') as archive:
        archive.writestr(result['output']+'/metadata.json', '{}')
    with pytest.raises(FileExistsError, match='history.zip'):
        training_plan(tmp_path, registry, 'disease/maize', 'v2-balanced-001')


def test_dedicated_detection_recipe_and_unsafe_run_ids_are_not_shared_training_plans(tmp_path):
    registry = task_fixture(tmp_path)
    for run_id in ['../models', 'A', '..', 'nested/run']:
        with pytest.raises(ValueError, match='run-id'):
            training_plan(tmp_path, registry, 'disease/maize', run_id)
    with pytest.raises(ValueError, match='escapes'):
        project_path(tmp_path, '../outside')
    registry['tasks']['disease/maize']['training_entrypoint'] = 'scripts/carrot_disease/develop_optima.py'
    with pytest.raises(ValueError, match='dedicated'):
        training_plan(tmp_path, registry, 'disease/maize', 'v2-new')


def test_repository_registry_keeps_crop_roots_and_supported_labels_distinct():
    root = Path(__file__).resolve().parents[2]
    registry = json.loads((root/'configs/models/workspaces.json').read_text())
    assert set(registry['tasks']) == {'crop-identification', *(f'disease/{crop}' for crop in
        ['wheat', 'maize', 'peanut', 'tomato', 'cucumber', 'radish', 'carrot'])}
    assert registry['tasks']['disease/radish']['workspaces'][0]['data_root'] == '.'
    assert registry['tasks']['disease/carrot']['workspaces'][0]['data_root'] == 'data'
    assert registry['tasks']['disease/maize']['labels'] == 'data/maize/prepared/labels.json'

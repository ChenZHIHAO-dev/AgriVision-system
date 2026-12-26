"""Configuration-only source onboarding on generated metadata, no actual members."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ml.agrivision_ml.dataset_adapter import adapt_rows

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = sorted((ROOT / 'configs/datasets/adapters').glob('*.json'))


def synthetic_rows(config):
    return [{'path': f'fixture-{i}.jpg', 'label': label, 'sha256': f'{i:064x}',
             'source_release': config['source_release'] if config['source_release'] != 'must-be-bound-per-manifest' else 'synthetic-release-v1',
             'organ': config['organ'], 'group': '', 'split': 'reference'}
            for i, label in enumerate(config['class_map'])]


@pytest.mark.parametrize('config_path', CONFIGS, ids=lambda path: path.stem)
def test_all_declared_author_labels_use_same_core_and_cli(tmp_path, config_path):
    config = json.loads(config_path.read_text())
    rows = synthetic_rows(config)
    normalized = adapt_rows(config_path, rows)
    assert [row['label'] for row in normalized] == list(config['class_map'].values())
    assert [row['author_label'] for row in normalized] == list(config['class_map'])
    assert all(row['group'] == 'unknown' and row['training_allowed'] is False
               and row['protection_receipt_status'] == 'unverified' for row in normalized)
    source, output = tmp_path / 'source.jsonl', tmp_path / 'normalized.jsonl'
    source.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    command = [sys.executable, '-B', '-m', 'ml.agrivision_ml.dataset_adapter', '--adapter', str(config_path),
               '--input', str(source), '--output', str(output)]
    result = subprocess.run(command, cwd=ROOT, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert [json.loads(line) for line in output.read_text().splitlines()] == normalized


@pytest.mark.parametrize('config_path', CONFIGS, ids=lambda path: path.stem)
@pytest.mark.parametrize('invalid', ['missing-organ', 'empty-organ', 'wrong-organ', 'unmapped-label', 'missing-split'])
def test_invalid_rows_rejected_without_cli_output(tmp_path, config_path, invalid):
    config = json.loads(config_path.read_text())
    row = synthetic_rows(config)[0]
    if invalid == 'missing-organ': row.pop('organ')
    elif invalid == 'empty-organ': row['organ'] = ''
    elif invalid == 'wrong-organ': row['organ'] = 'whole_plant' if config['organ'] != 'whole_plant' else 'leaf'
    elif invalid == 'unmapped-label': row['label'] = 'unmapped-fixture-label'
    else: row.pop('split')
    with pytest.raises(ValueError):
        adapt_rows(config_path, [row])
    source, output = tmp_path / 'source.jsonl', tmp_path / 'rejected.jsonl'
    source.write_text(json.dumps(row)+'\n')
    result = subprocess.run([sys.executable, '-B', '-m', 'ml.agrivision_ml.dataset_adapter',
        '--adapter', str(config_path), '--input', str(source), '--output', str(output)], cwd=ROOT, capture_output=True)
    assert result.returncode != 0 and not output.exists()

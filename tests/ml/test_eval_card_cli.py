"""CLI fixtures validate evidence mechanics, never real API/model operations."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_research_cli_missing_receipts_cannot_emit_green(tmp_path):
    state, output = tmp_path / 'research.json', tmp_path / 'research-card.json'
    state.write_text(json.dumps({'schema_version': 1, 'scope': 'research-checkpoint'}))
    result = subprocess.run([sys.executable, '-B', '-m', 'ml.agrivision_ml.eval_card',
        '--research-state', str(state), '--evidence-root', str(tmp_path), '--output', str(output)],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1, result.stderr
    card = json.loads(output.read_text(encoding='utf-8'))
    assert card['status'] == 'unknown' and len(card['checks']) == 6
    assert not card['admission_issued'] and not card['production_authorized']


def invoke(tmp_path, suite, observations, evidence_root=None):
    suite_path, obs_path, output = (tmp_path / name for name in ('suite.json', 'observations.json', 'card.json'))
    suite_path.write_text(json.dumps(suite), encoding='utf-8')
    obs_path.write_text(json.dumps(observations), encoding='utf-8')
    args = [sys.executable, '-B', '-m', 'ml.agrivision_ml.eval_card', '--suite', str(suite_path),
            '--observations', str(obs_path), '--output', str(output)]
    if evidence_root is not None:
        args += ['--evidence-root', str(evidence_root)]
    return subprocess.run(args, cwd=ROOT, capture_output=True, text=True), output


def test_public_example_is_explicitly_synthetic_and_cannot_pass_quality(tmp_path):
    suite = json.loads((ROOT / 'configs/routing/eval_suite.json').read_text())
    observations = [{'case_id': 'contract_check', 'passed': True,
                     'evidence_type': 'synthetic', 'evidence': 'generated unit fixture only'}]
    result, output = invoke(tmp_path, suite, observations)
    assert result.returncode == 0, result.stderr
    card = json.loads(output.read_text())
    assert card['functional_pass'] and card['evidence_scope'] == 'synthetic-only'
    assert not card['quality_gate_passed'] and not card['field_verified']
    assert card['scientific_metrics'] is None
    before = output.read_bytes()
    result, _ = invoke(tmp_path, suite, observations)
    assert result.returncode != 0 and output.read_bytes() == before


def api_case(receipt):
    return {'id': 'authenticated_live', 'evidence_kind': 'api-functional',
            'source_snapshot_sha256': 'b' * 64, 'receipt': receipt}


def api_suite(case):
    return {'schema_version': 2, 'id': 'fixture-only', 'scope': 'functional-only', 'required_cases': [case]}


def observation(receipt):
    return [{'case_id': 'authenticated_live', 'passed': True,
             'evidence_type': 'real-functional', 'evidence': receipt}]


@pytest.mark.parametrize('root_supplied', [False, True])
def test_missing_private_receipt_fails_with_nonzero_exit(tmp_path, root_supplied):
    receipt = {'file': 'missing.json', 'sha256': 'a' * 64}
    result, output = invoke(tmp_path, api_suite(api_case(receipt)), observation(receipt),
                            tmp_path if root_supplied else None)
    assert result.returncode == 1, result.stderr
    card = json.loads(output.read_text())
    assert not card['functional_pass'] and card['failed_cases'] == ['authenticated_live']
    assert not card['quality_gate_passed']


def test_explicit_relative_receipt_binding_with_synthetic_fixture(tmp_path):
    fixture = tmp_path / 'receipt.json'
    fixture.write_text(json.dumps({'transport': 'loopback-http', 'source_snapshot_sha256': 'b' * 64,
        'checks': {'authenticated_meta_http': 200, 'anonymous_cases_http': 401}}))
    receipt = {'file': fixture.name, 'sha256': hashlib.sha256(fixture.read_bytes()).hexdigest()}
    result, output = invoke(tmp_path, api_suite(api_case(receipt)), observation(receipt), tmp_path)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text())['evidence_scope'] == 'receipt-bound'
    # This generated fixture is solely a validator test, never exported as real evidence.
    output.unlink()
    fixture.write_text('{}')
    result, output = invoke(tmp_path, api_suite(api_case(receipt)), observation(receipt), tmp_path)
    assert result.returncode == 1
    assert not json.loads(output.read_text())['functional_pass']


def test_v1_requires_explicit_migration(tmp_path):
    result, output = invoke(tmp_path, {'schema_version': 1}, [])
    assert result.returncode != 0 and 'migrate v1' in result.stderr
    assert not output.exists()

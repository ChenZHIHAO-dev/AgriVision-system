"""Clean-checkout examples and legacy migration use synthetic metadata only."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ml.agrivision_ml.dataset_adapter import adapt_rows

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('name', ['cucumber', 'maize', 'tomato', 'crop-identification'])
def test_example_adapter_is_complete_and_does_not_infer_organs_or_splits(tmp_path, name):
    path = ROOT/'configs/datasets/adapters'/f'{name}.json'
    config = json.loads(path.read_text())
    row = {'path':'synthetic.jpg','label':next(iter(config['class_map'])), 'sha256':'a'*64,
           'source_release':'synthetic-author-v1','organ':config['organ'],'split':'reference'}
    result = adapt_rows(path, [row])[0]
    assert result['split'] == 'reference' and result['training_allowed'] is False
    for missing, message in [('organ','migrate legacy'), ('split','default split')]:
        with pytest.raises(ValueError, match=message):
            adapt_rows(path, [{k:v for k,v in row.items() if k != missing}])


def test_cli_is_reproducible_and_never_overwrites_or_grants_admission(tmp_path):
    config = ROOT/'configs/datasets/adapters/cucumber.json'
    label = next(iter(json.loads(config.read_text())['class_map']))
    row = {'path':'synthetic.jpg','label':label,'organ':'leaf','split':'test','sha256':'a'*64,
           'source_release':'synthetic-v1','verified':True,'training_allowed':True}
    source, output = tmp_path/'input.jsonl', tmp_path/'output.jsonl'
    source.write_text(json.dumps(row)+'\n')
    args = [sys.executable,'-m','ml.agrivision_ml.dataset_adapter','--adapter',str(config),
            '--input',str(source),'--output',str(output)]
    subprocess.run(args, cwd=ROOT, check=True, capture_output=True)
    before = output.read_bytes()
    normalized = json.loads(before)
    assert normalized['split'] == 'test' and not normalized['training_allowed']
    assert normalized['protection_receipt_status'] == 'unverified' and 'verified' not in normalized
    assert subprocess.run(args, cwd=ROOT, capture_output=True).returncode != 0
    assert output.read_bytes() == before
    source.write_text(json.dumps({k:v for k,v in row.items() if k!='organ'})+'\n')
    fresh = tmp_path/'missing-organ.jsonl'; args[-1] = str(fresh)
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
    assert result.returncode != 0 and 'migrate legacy' in result.stderr
    assert not fresh.exists()

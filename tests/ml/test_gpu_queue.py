import json
import subprocess
import sys

import pytest

from ml.agrivision_ml.gpu_queue import gpu_lease


def owner_record(path):
    # Windows denies reads of the OS-locked first byte, including this process.
    with path.open('rb') as stream:
        stream.seek(1)
        return json.loads(stream.read())


def test_gpu_lease_excludes_another_process_and_can_be_reacquired(tmp_path):
    lock = tmp_path / 'queue.lock'
    code = """
from pathlib import Path
import sys
from ml.agrivision_ml.gpu_queue import gpu_lease
try:
    with gpu_lease(Path(sys.argv[1]), 'child', timeout=.2):
        raise AssertionError('Concurrent lease incorrectly acquired')
except TimeoutError:
    print('blocked')
"""
    with gpu_lease(lock, 'parent'):
        result = subprocess.run([sys.executable, '-c', code, str(lock)], capture_output=True, text=True, timeout=5)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == 'blocked'
        assert owner_record(lock)['owner'] == 'parent'
    with gpu_lease(lock, 'next'):
        assert owner_record(lock)['owner'] == 'next'
    assert owner_record(lock)['status'] == 'released'


def test_gpu_lease_releases_after_exception_without_deleting_owner_receipt(tmp_path):
    lock, receipt = tmp_path / 'queue.lock', tmp_path / 'receipt.json'
    with pytest.raises(ValueError, match='worker failed'):
        with gpu_lease(lock, 'failed', receipt=receipt):
            raise ValueError('worker failed')
    assert json.loads(receipt.read_text())['status'] == 'released'
    with gpu_lease(lock, 'recovery', timeout=.1):
        assert owner_record(lock)['owner'] == 'recovery'

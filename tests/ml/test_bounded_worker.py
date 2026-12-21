"""Exercise actual Windows child processes, including the venv launcher boundary."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pytest


ROOT = Path(__file__).resolve().parents[2]
PWSH = shutil.which("pwsh")
pytestmark = pytest.mark.skipif(sys.platform != "win32" or not PWSH, reason="Windows PowerShell 7 watchdog")
WORKER = """
import json, os, sys, time
from pathlib import Path
receipt, mode, payload, foreign_pid = sys.argv[1:]
if mode == 'creates_directory':
    assert not Path(receipt).parent.exists(), 'supervisor precreated the worker-owned phase'
    Path(receipt).parent.mkdir(parents=True)
elif mode == 'requires_directory':
    assert Path(receipt).parent.is_dir(), 'default supervisor stopped preparing receipt directories'
Path(receipt).write_text(json.dumps({'worker_pid': int(foreign_pid) if mode == 'foreign' else os.getpid(), 'payload': payload}), encoding='utf-8')
print(json.dumps({'payload': payload}), flush=True)
if mode == 'memory':
    allocation = bytearray(128 * 1024 * 1024)
    for index in range(0, len(allocation), 4096): allocation[index] = 1
    time.sleep(5)
elif mode in {'timeout', 'foreign'}:
    time.sleep(10)
else:
    until = time.monotonic() + 1.5
    while time.monotonic() < until:
        sum(value * value for value in range(5000))
        time.sleep(0.02)
    raise SystemExit(7 if mode == 'error' else 0)
"""


def ps_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


@pytest.fixture
def bounded_directory():
    base = (ROOT / ".cache/bounded-worker-tests").resolve()
    base.mkdir(parents=True, exist_ok=True)
    path = Path(tempfile.mkdtemp(prefix="bounded-", dir=base))
    yield path
    # Only this fixture's verified generated directory can be removed.
    resolved = path.resolve()
    assert resolved.is_relative_to(base) and resolved.name.startswith("bounded-")
    shutil.rmtree(resolved)


@pytest.mark.parametrize(("mode", "expected_code", "expected_reason"), [
    ("success", 0, None),
    ("creates_directory", 0, None),
    ("requires_directory", 0, None),
    ("error", 7, "worker_exit_nonzero"),
    ("timeout", 124, "external_wall_exceeded"),
    ("memory", 137, "actual_worker_rss_exceeded"),
    ("foreign", 125, "supervisor_error:"),
])
def test_actual_pid_resource_and_exit_guards(bounded_directory, mode, expected_code, expected_reason):
    directory = bounded_directory
    fixture = directory / "fixture.py"
    fixture.write_text(WORKER, encoding="utf-8")
    receipt, supervisor = directory / "process.json", directory / "supervisor.json"
    if mode in {"creates_directory", "requires_directory"}:
        receipt = directory / "worker-owned-phase" / "process.json"
    stdout, stderr = directory / "stdout.log", directory / "stderr.log"
    payload = "spaces & double \"quote\" and single 'quote'"
    arguments = [str(fixture), str(receipt), mode, payload, str(os.getpid())]
    command = (
        "& " + ps_quote(ROOT / "scripts/Invoke-BoundedWorker.ps1")
        + " -FilePath " + ps_quote(sys.executable)
        + " -ArgumentList @(" + ",".join(ps_quote(value) for value in arguments) + ")"
        + " -ProcessReceipt " + ps_quote(receipt)
        + " -StdoutLog " + ps_quote(stdout) + " -StderrLog " + ps_quote(stderr)
        + " -SupervisorReceipt " + ps_quote(supervisor)
        + " -WallSeconds " + ("1" if mode == "timeout" else "10")
        + " -MaxRssBytes " + str(64 * 1024 * 1024 if mode == "memory" else 256 * 1024 * 1024)
        + (" -WorkerCreatesReceiptDirectory" if mode == "creates_directory" else "")
        + "; exit $LASTEXITCODE"
    )
    completed = subprocess.run([PWSH, "-NoProfile", "-NonInteractive", "-Command", command],
                               cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert completed.returncode == expected_code, completed.stdout + completed.stderr
    result = json.loads(supervisor.read_text(encoding="utf-8-sig"))
    worker = json.loads(receipt.read_text(encoding="utf-8"))
    assert worker["payload"] == payload
    assert result["logs_complete"] is True
    if mode == "foreign":
        assert result["reason"].startswith(expected_reason)
        assert result["actual_worker_parent_chain_verified"] is False
        assert result["actual_worker_pid"] is None
        assert result["stopped_only_owned_task"] is True
        # Reaching this assertion proves the unrelated parent test process survived.
        assert os.getpid() == worker["worker_pid"]
        return
    assert result["reason"] == expected_reason
    assert result["actual_worker_pid"] == worker["worker_pid"]
    assert result["actual_worker_parent_chain_verified"] is True
    assert result["actual_worker_observed_alive"] is True
    assert result["actual_worker_observed_peak_rss_bytes"] > 0
    assert result["stopped_only_owned_task"] is (mode in {"timeout", "memory"})
    assert json.loads(stdout.read_text(encoding="utf-8").strip())["payload"] == payload
    if mode == "memory":
        assert result["actual_worker_observed_peak_rss_bytes"] > 64 * 1024 * 1024
    if mode == "timeout":
        assert 1 <= result["external_elapsed_seconds"] < 4

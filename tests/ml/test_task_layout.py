"""Task reorganization keeps old imports and command-line entry points usable."""
from importlib import import_module
import io
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest


ROOT = Path(__file__).resolve().parents[2]
ALIASES = (
    ("prepare_wheat_cn", "tasks.disease.wheat.prepare"),
    ("preprocessing.cucumber_sources", "tasks.disease.cucumber.sources"),
    ("preprocessing.planthead_peanut", "tasks.disease.peanut.sources"),
    ("preprocessing.tomato_source", "tasks.disease.tomato.sources"),
    ("preprocessing.tomato_taiwan", "tasks.disease.tomato.taiwan"),
    ("preprocessing.crop_review", "tasks.disease.review"),
    ("preprocessing.species_review", "tasks.crop_identification.review"),
)


@pytest.mark.parametrize("old,new", ALIASES)
def test_legacy_import_is_same_module_and_keeps_global_overrides(old, new, monkeypatch):
    legacy = import_module("ml.agrivision_ml." + old)
    canonical = import_module("ml.agrivision_ml." + new)
    assert legacy is canonical
    if hasattr(canonical, "ROOT"):
        assert canonical.ROOT == ROOT
        monkeypatch.setattr(legacy, "ROOT", ROOT / "isolated-test-root")
        assert canonical.ROOT == ROOT / "isolated-test-root"


@pytest.mark.parametrize("old,new,option", (
    (ALIASES[0][0], ALIASES[0][1], "--sources"),
    (ALIASES[1][0], ALIASES[1][1], "--download"),
    (ALIASES[3][0], ALIASES[3][1], "--download"),
    (ALIASES[5][0], ALIASES[5][1], "--crop"),
    (ALIASES[6][0], ALIASES[6][1], "--prepare"),
))
def test_old_and_canonical_cli_help_never_executes_data_pipeline(old, new, option, tmp_path):
    for module in (old, new):
        result = subprocess.run(
            [sys.executable, "-m", "ml.agrivision_ml." + module, "--help"],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
            timeout=20,
        )
        assert result.returncode == 0, result.stderr
        assert option in result.stdout
        assert "RuntimeWarning" not in result.stderr
    assert list(tmp_path.iterdir()) == []


def test_relocated_wheat_source_reader_still_excludes_mixed_disease_labels():
    from ml.agrivision_ml.tasks.disease.wheat.prepare import yuanyang_items

    payload = io.BytesIO()
    with ZipFile(payload, "w") as archive:
        for name, labels in (("one", "3 0.5 0.5 0.4 0.4"), ("mixed", "0 0 0 1 1\n3 0 0 1 1")):
            archive.writestr(f"xiaomai/images/train/{name}.jpg", b"reader-does-not-decode-images")
            archive.writestr(f"xiaomai/labels/train/{name}.txt", labels)
    excluded = []
    with ZipFile(payload) as archive:
        rows = list(yuanyang_items(archive, excluded))
    assert [row[2] for row in rows] == ["wheat_stripe_rust"]
    assert excluded == [{"source": "henan-yuanyang-15621359", "original": "xiaomai/images/train/mixed.jpg", "reason": "multiple_classes"}]

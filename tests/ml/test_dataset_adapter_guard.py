import importlib.util
import json
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[2] / "ml/agrivision_ml/dataset_adapter.py"
spec = importlib.util.spec_from_file_location("adapter_candidate", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def config(tmp_path, **extra):
    value = {"schema_version": 1, "training_allowed": False, "organ": "leaf",
             "columns": {key: key for key in ("path", "label", "sha256", "group", "split")},
             "class_map": {"Author Healthy": "healthy"}, **extra}
    path = tmp_path / "adapter.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def row(**extra):
    return {"path": "images/sample.jpg", "label": "Author Healthy", "sha256": "a" * 64,
            "group": "", "split": "dev", "source_release": "author-v1", "organ": "leaf", **extra}


def test_statuses_are_whitelisted_and_always_unverified(tmp_path):
    result = module.adapt_rows(config(tmp_path), [row(training_allowed=True, verified=True,
        verification_status="verified", protection_receipt_status="approved", protection_reviewed=True,
        status="accepted_proxy", admission_status="approved", quality_gate_passed=True, field_verified=True,
        protection_receipt={"passed": True}, permissions={"train": True})])[0]
    assert result["training_allowed"] is False
    assert result["verification_status"] == result["protection_receipt_status"] == "unverified"
    assert result["admission_status"] == "not_admitted" and result["group"] == "unknown"
    assert set(result) == {"path", "label", "sha256", "group", "split", "source_release", "organ",
                           "author_label", "training_allowed", "verification_status", "protection_receipt_status", "admission_status"}
    assert result["author_label"] == "Author Healthy" and result["label"] == "healthy"


@pytest.mark.parametrize("allowed", [True, 0, 1, None, "false"])
def test_config_must_explicitly_disable_training(tmp_path, allowed):
    with pytest.raises(ValueError, match="training_allowed"):
        module.adapt_rows(config(tmp_path, training_allowed=allowed), [row()])


def test_missing_training_declaration_rejected(tmp_path):
    path = config(tmp_path)
    value = json.loads(path.read_text())
    value.pop("training_allowed")
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        module.adapt_rows(path, [row()])


@pytest.mark.parametrize("path", ["../x.jpg", "a/../../x.jpg", "/x.jpg", "C:/x.jpg", "C:x.jpg",
    "\\x.jpg", "\\\\server\\share\\x.jpg", "\\\\?\\C:\\x.jpg", "a\\..\\x.jpg", "a/x.jpg:stream",
    "a//x.jpg", "a/./x.jpg", "a/CON.jpg", "a/x. /z.jpg", " x.jpg", "x.jpg ", "a\x00x.jpg", None, 12])
def test_posix_and_windows_escapes_rejected(tmp_path, path):
    with pytest.raises(ValueError):
        module.adapt_rows(config(tmp_path), [row(path=path)])


def test_windows_relative_separator_normalizes_without_escape(tmp_path):
    assert module.adapt_rows(config(tmp_path), [row(path="images\\sample.jpg")])[0]["path"] == "images/sample.jpg"


@pytest.mark.parametrize("bad", [None, "", " ", "unknown", "pending", "must-be-bound-per-manifest", 123, {}])
def test_source_release_required(tmp_path, bad):
    with pytest.raises(ValueError):
        module.adapt_rows(config(tmp_path), [row(source_release=bad)])


@pytest.mark.parametrize("bad", [None, 123, True, [], "A" * 64, "a" * 63, "g" * 64])
def test_sha_type_and_format(tmp_path, bad):
    with pytest.raises(ValueError):
        module.adapt_rows(config(tmp_path), [row(sha256=bad)])


@pytest.mark.parametrize("bad", [None, "", "unknown", "edible_organ", "whole_plant", 1, []])
def test_organ_must_match_explicitly(tmp_path, bad):
    with pytest.raises(ValueError):
        module.adapt_rows(config(tmp_path), [row(organ=bad)])


@pytest.mark.parametrize("bad", [None, "", "pending", "TRAIN", True, [], "train/../test"])
def test_split_cannot_be_invented(tmp_path, bad):
    with pytest.raises(ValueError):
        module.adapt_rows(config(tmp_path), [row(split=bad)])


@pytest.mark.parametrize("split", sorted(module.SPLITS))
def test_legal_split_is_preserved_without_admission(tmp_path, split):
    result = module.adapt_rows(config(tmp_path), [row(split=split)])[0]
    assert result["split"] == split and result["training_allowed"] is False

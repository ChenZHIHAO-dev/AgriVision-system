import csv
import hashlib
import json
import zipfile

import numpy as np
import pytest
import torch
from torch import nn

from scripts.train_organ_head import LABELS, digest, fit_linear, joint_evaluation, package, tensor_identities, threshold_grid, validate_feature_source


def synthetic_data():
    train = np.repeat(np.eye(3), 4, axis=0).astype(np.float32)
    val = np.eye(3).astype(np.float32)
    rows = ([{"label": label, "split": "train"} for label in LABELS for _ in range(4)]
            + [{"label": label, "split": "val"} for label in LABELS])
    return np.vstack([train, val]), rows


def test_train_only_fit_and_scaling_fold_matches_deployed_linear():
    torch.set_num_threads(2)
    x, rows = synthetic_data()
    best, _, truth = fit_linear(x, rows, [1.0])
    assert best["macro_f1"] == 1
    changed = x.copy()
    changed[-3:] *= 100
    second, _, _ = fit_linear(changed, rows, [1.0])
    np.testing.assert_array_equal(best["weight"], second["weight"])
    np.testing.assert_array_equal(best["bias"], second["bias"])
    scores = nn.functional.linear(torch.from_numpy(x[-3:]), torch.from_numpy(best["weight"]),
                                  torch.from_numpy(best["bias"])).softmax(1).numpy()
    np.testing.assert_array_equal(scores, best["probabilities"])
    assert truth.tolist() == [0, 1, 2]


def test_threshold_search_blocks_package_when_nonleaf_errors_cannot_be_rejected():
    probabilities = np.array([[.95, .03, .02]] * 8 + [[.99, .005, .005], [.02, .03, .95]])
    chosen, grid = threshold_grid(probabilities, np.array([0] * 8 + [1, 2]), [.5, .9], [0, .1])
    assert chosen is None
    assert all(point["nonleaf_to_leaf"] == 1 for point in grid)
    x, rows = synthetic_data()
    rows[-1]["split"] = "test"
    with pytest.raises(ValueError, match="train/val"):
        fit_linear(x, rows, [.1])


@pytest.mark.parametrize('shadow', [False, True])
@pytest.mark.parametrize('classes', [16, 24])
def test_candidate_export_keeps_every_parent_tensor_and_releases_no_validation_flag(tmp_path, monkeypatch, shadow, classes):
    class TinyParent(nn.Module):
        def __init__(self, count):
            super().__init__()
            self.backbone = nn.Linear(4, 768)
            self.head = nn.Linear(768, count)

    old_labels = ['wheat', 'maize', 'peanut', 'rice', 'soybean', 'sweet_potato', 'rapeseed', 'sesame',
                  'tomato', 'cucumber', 'watermelon', 'pepper', 'grape', 'peach', 'carrot', 'radish']
    labels = old_labels + [f'new_crop_{index}' for index in range(classes - 16)]
    parent = TinyParent(classes)
    parent_dir = tmp_path / "parent"
    parent_dir.mkdir()
    torch.save(parent.state_dict(), parent_dir / "weights.pt")
    original_hash = digest(parent_dir / "weights.pt")
    original = tensor_identities(parent.state_dict())
    metadata = dict(task="crop_identification", labels=labels,
                    architecture="dinov2_vitb14_reg4", version="synthetic-parent", input_size=224,
                    weights_sha256=original_hash)
    config = dict(parent_bundle="parent", output="output", manifest_sha256="f" * 64,
                  inputs={"parent/weights.pt": original_hash},
                  shadow=dict(inactive_schema_defaults=dict(threshold=.95, margin=.2)))
    (tmp_path / "output").mkdir()
    monkeypatch.setattr("ml.agrivision_ml.model.build_model", lambda _architecture, count, **_kwargs: TinyParent(count))
    blocked = {}
    package(tmp_path, {**config, 'output': 'declined'}, metadata, np.ones((3, 768), dtype=np.float32),
            np.zeros(3, dtype=np.float32), None, blocked)
    assert blocked['package_emitted'] is False
    assert not (tmp_path / 'declined/candidate').exists()
    result = dict(standalone_nonleaf_to_leaf=1, standalone_nonleaf_support=36)
    package(tmp_path, config, metadata, np.ones((3, 768), dtype=np.float32), np.zeros(3, dtype=np.float32),
            None if shadow else dict(threshold=.8, margin=.1), result, shadow=shadow)
    candidate = tmp_path / "output/candidate"
    state = torch.load(candidate / "weights.pt", weights_only=True)
    assert tensor_identities({name: state[name] for name in original}) == original
    assert digest(parent_dir / "weights.pt") == original_hash
    emitted = json.loads((candidate / "metadata.json").read_text(encoding="utf-8"))
    assert emitted["labels"] == metadata["labels"]
    assert emitted["labels"][:16] == old_labels
    assert state['head.weight'].shape[0] == classes
    assert emitted["development_only"] is True
    assert emitted["organ_head"]["validated"] is False
    assert emitted["organ_head"]["development_only"] is True
    assert emitted['organ_head']['auto_screened_pending_human'] is True
    assert emitted['organ_head']['health_status'] == 'not_assessed'
    assert emitted['quality_gate_passed'] is (not shadow)
    if shadow:
        assert emitted['organ_head']['calibrated_operating_point'] is None
        assert emitted['release_stage'] == 'development_shadow_nonrouting'
    assert emitted["weights_sha256"] == digest(candidate / "weights.pt")
    assert emitted["weights_sha256"] != original_hash
    assert result["parent_tensors_unchanged"] is True


def test_reviewed_feature_reuse_rejects_a_different_parent_model(tmp_path):
    config = dict(parent_bundle="parent", manifest_sha256="a" * 64,
                  inputs={"parent/weights.pt": "b" * 64, "parent/metadata.json": "c" * 64},
                  feature_source=dict(manifest_sha256="a" * 64, parent_weights_sha256="d" * 64,
                                      parent_metadata_sha256="c" * 64))
    with pytest.raises(ValueError, match="parent model identity"):
        validate_feature_source(tmp_path, config)


def test_appended_train_reuse_preserves_every_existing_validation_row(tmp_path):
    def write_rows(path, rows):
        with path.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    base_rows = [dict(id='base', sha256='a' * 64, label='leaf', split='val', original_source_role='val')]
    extra = dict(id='extra', sha256='b' * 64, label='leaf', split='train', original_source_role='train')
    write_rows(tmp_path / 'base.csv', base_rows)
    write_rows(tmp_path / 'full.csv', base_rows + [extra])
    write_rows(tmp_path / 'audit.csv', [dict(id='extra', sha256='b' * 64, proposed_replay_status='eligible_for_review_only')])
    (tmp_path / 'features.pt').write_bytes(b'pinned synthetic feature payload')
    (tmp_path / 'features.json').write_bytes(b'pinned synthetic sidecar')
    dependencies = ['parent/weights.pt', 'parent/metadata.json', 'ml/agrivision_ml/model.py',
                    'ml/agrivision_ml/augmentation.py', 'ml/agrivision_ml/preprocessing/images.py',
                    'scripts/crop20_development.py']
    original = dict(manifest='base.csv', manifest_sha256=digest(tmp_path / 'base.csv'), parent_bundle='parent',
                    parent_crop_labels=['crop'], labels=list(LABELS), batch_size=8,
                    max_image_pixels=16000000, max_image_bytes=8388608, inputs={name: 'e' * 64 for name in dependencies})
    old_config = json.dumps(original).encode()
    old_code = b'frozen extraction source'
    with zipfile.ZipFile(tmp_path / 'source.zip', 'w') as archive:
        archive.writestr('configs/experiments/organ-head.json', old_config)
        archive.writestr('scripts/train_organ_head.py', old_code)
    source = dict(config_sha256=hashlib.sha256(old_config).hexdigest(), script_sha256=hashlib.sha256(old_code).hexdigest(),
                  manifest='base.csv', manifest_sha256=digest(tmp_path / 'base.csv'), added_train_count=1,
                  parent_weights_sha256='e' * 64, parent_metadata_sha256='e' * 64,
                  recipe_snapshot='source.zip', recipe_snapshot_sha256=digest(tmp_path / 'source.zip'),
                  features='features.pt', feature_sha256=digest(tmp_path / 'features.pt'),
                  sidecar_sha256=digest(tmp_path / 'features.json'))
    config = {**original, 'manifest': 'full.csv', 'manifest_sha256': digest(tmp_path / 'full.csv'),
              'base_feature_source': source, 'replay_audit': 'audit.csv'}
    validate_feature_source(tmp_path, config)
    changed = [{**base_rows[0], 'label': 'edible_organ'}, extra]
    write_rows(tmp_path / 'full.csv', changed)
    with pytest.raises(ValueError, match='frozen base/val'):
        validate_feature_source(tmp_path, config)


def test_joint_crop_rejection_does_not_erase_standalone_organ_failure():
    rows = [dict(id='leaf', label='leaf', crop_id='maize'),
            dict(id='fruit', label='edible_organ', crop_id='Fragaria vesca')]
    parent = dict(labels=['maize', 'wheat'], temperature=.9, threshold=.95, margin=.25)
    organ = np.array([[.99, .005, .005], [.9517, .0482, .0001]], dtype=np.float32)
    report = joint_evaluation(torch.zeros(2, 2), rows, organ, torch.zeros(2, 2), torch.zeros(2),
                              parent, [.5, .95], [0, .2])
    assert len(report['points']) == 4
    assert all(point['nonleaf_wrong_leaf'] == 0 for point in report['points'])
    assert report['standalone_organ_failure_preserved']['errors'] == 1
    assert report['standalone_organ_failure_preserved']['quality_gate_passed'] is False
    assert report['predictions'][1]['crop_accepted'] is False

import json

import pytest

pytest.importorskip('pycocotools')
from scripts.carrot_disease.detection_metrics import coco_metrics


@pytest.fixture
def coco(tmp_path):
    path = tmp_path / 'gt.json'
    path.write_text(json.dumps({'info': {}, 'images': [{'id': 1}, {'id': 2}],
                               'categories': [{'id': 1, 'name': 'lesion'}], 'annotations': []}))
    return path


def empty(image_id):
    return {'image_id': image_id, 'boxes': [], 'scores': [], 'labels': []}


@pytest.mark.parametrize('predictions', [[empty(1)], [empty(1), empty(1)], [empty(1), empty(3)]])
def test_missing_duplicate_or_foreign_frames_are_rejected(coco, predictions):
    with pytest.raises(ValueError, match='every COCO image exactly once'):
        coco_metrics(coco, predictions)


def test_cap_is_explicit_and_does_not_confuse_observed_maximum(coco):
    predictions = [empty(1), empty(2)]
    assert coco_metrics(coco, predictions)['model_output_cap'] is None
    report = coco_metrics(coco, predictions, model_output_cap=100)
    assert report['model_output_cap'] == 100
    assert report['observed_max_predictions_per_image'] == 0
    assert report['images_at_output_cap'] == 0


@pytest.mark.parametrize('box,score,label', [([0, 0, 1, 1], .8, 2), ([1, 1, 0, 0], .8, 1),
                                          ([0, 0, 1, 1], float('nan'), 1)])
def test_invalid_class_geometry_or_scores_fail(coco, box, score, label):
    predictions = [{'image_id': 1, 'boxes': [box], 'scores': [score], 'labels': [label]}, empty(2)]
    with pytest.raises(ValueError):
        coco_metrics(coco, predictions, model_output_cap=100)

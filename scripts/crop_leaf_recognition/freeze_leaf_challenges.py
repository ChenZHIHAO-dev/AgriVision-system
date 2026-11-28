"""Freeze human-reviewed species challenges before the fixed winner is predicted.

All inputs are real, licensed photos. Manual crops are a separate native-pixel
domain, never an automatic organ detector or additional independent plants.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'data/crop-identification/leaf-expansion'
DEST = BASE / 'evaluation'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def table(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row.get(key, '') for key in fields} for row in rows)


def main(review_sha):
    if (DEST / 'cohorts.json').exists():
        raise FileExistsError('Challenge already frozen; do not silently replace it')
    review_path = BASE / 'review/radish-research-visual-review.json'
    assert sha(review_path) == review_sha
    review = load(review_path)
    assert review['completed'] and not review['predictions_consulted']
    assert '\ufffd' not in json.dumps(review, ensure_ascii=False)
    collection_path = ROOT / review['source_collection']
    assert sha(collection_path) == review['source_collection_sha256']
    collection = {row['id']: row for row in load(collection_path)['images']}
    initial_path = BASE / 'review/initial-leaf-human-review.json'
    assert sha(initial_path) == 'a5a493d622a81320d3eeea90f32ab71b6f31c614e3a566d8ecbb60e501e416bd'
    initial = load(initial_path)
    assert not initial['model_predictions_consulted']
    raw = [{**row, 'split': 'test'} for row in initial['selected']]
    for item in review['images']:
        if item['decision'] != 'keep':
            continue
        original = collection[item['id']]
        assert original['sha256'] == item['sha256']
        assert item['domain'] in {'leaf_single', 'foliage_only'}
        raw.append({**original, **item, 'split': 'test',
                    'review': 'human_pre_prediction_organ_QC',
                    'role': 'new observer/observation challenge; never train/val'})
    assert len({row['sha256'] for row in raw}) == len(raw)
    raw_observations = {row['group'] for row in raw}
    derived = []
    roi_dir = DEST / 'manual-roi'
    roi_dir.mkdir(parents=True, exist_ok=True)
    for item in review['proposed_rois']:
        assert item['group'] not in raw_observations
        original = collection[item['source_id']]
        source_path = ROOT / item['source_path']
        assert sha(source_path) == item['source_sha256'] == original['sha256']
        box = item['box_xyxy']
        with Image.open(source_path) as source:
            source = ImageOps.exif_transpose(source).convert('RGB')
            assert source.size == (item['source_width'], item['source_height'])
            assert 0 <= box[0] < box[2] <= source.width
            assert 0 <= box[1] < box[3] <= source.height
            assert min(box[2] - box[0], box[3] - box[1]) >= 96
            path = roi_dir / (item['source_id'].split(':')[-1] + '.png')
            assert not path.exists()
            source.crop(box).save(path)
        derived.append({**original, **item, 'path': path.relative_to(ROOT).as_posix(),
                        'label': 'radish', 'sha256': sha(path), 'split': 'test',
                        'source': 'inaturalist-radish-research-manual-roi',
                        'width': box[2] - box[0], 'height': box[3] - box[1],
                        'box_xyxy': json.dumps(box),
                        'role': 'derived already-localized leaf input, not raw phone validation'})
    assert len({row['group'] for row in derived}) == len(derived)
    taiwan_path = ROOT / 'data/tomato/evaluation/taiwan-supported.csv'
    taiwan = [{**row, 'source_label': row['label'], 'label': 'tomato',
               'group': 'taiwan-source:capture-unknown', 'domain': 'leaf_single',
               'source': 'mendeley-ngdgg79rzb-v1-taiwan', 'split': 'test',
               'role': 'whole-source species holdout; previously used disease evaluation; author-preprocessed 227px; capture groups unknown'}
              for row in csv_rows(taiwan_path)]
    # All three checks remain separate. No single-leaf/foliage/ROI count pooling.
    pools = [('new-observer-leaf', raw, 'independent_leaf', ['leaf_single', 'foliage_only']),
             ('manual-radish-leaf-roi', derived, 'independent_leaf', ['manual_leaf_roi']),
             ('taiwan-tomato-leaf', taiwan, 'independent_leaf', ['leaf_single'])]
    fixed = csv_rows(BASE / 'prepared/manifest.csv')
    fixed += csv_rows(BASE / 'prepared/frozen-final779.csv')
    fixed += csv_rows(BASE / 'prepared/root-regression82.csv')
    blocked = {key: {row[key] for row in fixed} for key in ('path', 'sha256', 'group')}
    seen = {key: set() for key in blocked}
    config = {'frozen_before_predictions': True, 'cohorts': []}
    reports = []
    for name, rows, role, domains in pools:
        assert rows
        for key in blocked:
            values = {row[key] for row in rows}
            assert not values & blocked[key], (name, key, 'fixed-data overlap')
            assert not values & seen[key], (name, key, 'cross-challenge overlap')
            seen[key].update(values)
        for row in rows:
            image = (ROOT / row['path']).resolve()
            assert image.is_relative_to(ROOT) and sha(image) == row['sha256']
        manifest = DEST / (name + '.csv')
        sources = DEST / (name + '-sources.csv')
        table(manifest, rows, ['path', 'label', 'group', 'sha256', 'split'])
        table(sources, rows)
        config['cohorts'].append({'name': name, 'manifest': manifest.relative_to(ROOT).as_posix(),
                                  'manifest_sha256': sha(manifest),
                                  'sources': sources.relative_to(ROOT).as_posix(),
                                  'sources_sha256': sha(sources), 'role': role,
                                  'primary_domains': domains})
        reports.append({'name': name, 'images': len(rows),
                        'groups': len({row['group'] for row in rows}),
                        'counts': dict(Counter(row['label'] + ':' + row['domain'] for row in rows))})
    identities = {'review_sha256': review_sha, 'initial_review_sha256': sha(initial_path),
                  'radish_collection_sha256': sha(collection_path),
                  'taiwan_original_manifest_sha256': sha(taiwan_path)}
    for name, value in [('cohorts.json', config), ('freeze-report.json', {
        'frozen_before_predictions': True, 'identities': identities, 'cohorts': reports,
        'exact_path_sha_group_cross_fixed_overlap': 0,
        'exact_path_sha_group_cross_challenge_overlap': 0,
        'limitations': ['New iNaturalist observers are a new collection, not a new platform: old training includes other iNaturalist authors.',
                       'Public author aliases cannot all be disambiguated.',
                       'Radish counts remain sparse by domain; manual crops do not create independent plants.',
                       'Taiwan leaf source was previously used in disease assessment; species model never trained/validated on it.',
                       'Aerial segmented strips excluded from the phone-leaf challenge.',
                       'Commons retrieval stopped on HTTP429; no bypass, route change or additional requests.']})]:
        (DEST / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'config': str((DEST / 'cohorts.json').relative_to(ROOT)),
                      'config_sha256': sha(DEST / 'cohorts.json'), 'cohorts': reports}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review-sha256', required=True)
    main(parser.parse_args().review_sha256)

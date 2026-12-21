"""SHA-bound saved-prediction diagnostics; no image decoding, fitting or routing."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def verify_inputs(config):
    for name, expected in config['inputs_sha256'].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or digest(path) != expected:
            raise ValueError(f'Input identity changed: {name}')


def bound(config, name):
    if name not in config['inputs_sha256']:
        raise ValueError(f'Unbound input: {name}')
    path = (ROOT / name).resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Input outside repository')
    return path


def identity(row):
    keys = ('path', 'sha256', 'group', 'label')
    if any(not row.get(key) for key in keys):
        raise ValueError('Missing path/SHA/group/label identity')
    return tuple(row[key] for key in keys)


def pair_exact(reference, candidate):
    def index(rows):
        result = {}
        for row in rows:
            key = identity(row)
            if key in result:
                raise ValueError('Duplicate prediction identity')
            result[key] = row
        return result
    left, right = index(reference), index(candidate)
    if left.keys() != right.keys():
        raise ValueError('Prediction populations differ; no partial intersection allowed')
    return [(left[key], right[key]) for key in left]


def policy(logits, labels, temperature, threshold, margin):
    if len(logits) != len(labels) or len(labels) < 2 or temperature <= 0:
        raise ValueError('Invalid label columns or temperature')
    if not all(math.isfinite(float(x)) for x in logits):
        raise ValueError('Nonfinite saved logits')
    scaled = [float(x) / temperature for x in logits]
    maximum = max(scaled)
    exp = [math.exp(x - maximum) for x in scaled]
    denominator = sum(exp)
    probabilities = [x / denominator for x in exp]
    order = sorted(range(len(labels)), key=lambda i: -probabilities[i])
    score = probabilities[order[0]]
    gap = score - probabilities[order[1]]
    return labels[order[0]], score >= threshold and gap >= margin


def source_of(row):
    if row.get('source'):
        return row['source']
    parts = row['path'].replace('\\', '/').split('/')
    return parts[parts.index('sources') + 1] if 'sources' in parts else 'unrecorded_source'


def summarize(rows, labels, *, unknown=False):
    if not rows:
        return {'images': 0, 'status': 'unmeasured', 'accuracy': None, 'coverage': None}
    if len({identity(row) for row in rows}) != len(rows):
        raise ValueError('Repeated prediction identity')
    if len(set(labels)) != len(labels):
        raise ValueError('Duplicate label columns')
    if any(row['predicted'] not in labels or type(row['accepted']) is not bool for row in rows):
        raise ValueError('Invalid prediction label or acceptance')
    if not unknown and any(row['label'] not in labels for row in rows):
        raise ValueError('Unsupported truth in supported cohort')
    accepted = [row for row in rows if row['accepted']]
    result = {'images': len(rows), 'unique_image_sha256': len({r['sha256'] for r in rows}),
              'declared_groups': len({(source_of(r), r['group']) for r in rows}),
              'group_interpretation': 'Declared groups, not verified independent plants',
              'accepted': len(accepted), 'coverage': len(accepted) / len(rows),
              'accepted_prediction_counts': dict(Counter(r['predicted'] for r in accepted))}
    if unknown:
        result.update(unknown_false_accepts=len(accepted), unknown_false_accept_rate=len(accepted) / len(rows),
                      accuracy=None, accepted_accuracy=None)
        return result
    matrix = [[0] * len(labels) for _ in labels]
    for row in rows:
        matrix[labels.index(row['label'])][labels.index(row['predicted'])] += 1
    per_class = []
    for i, label in enumerate(labels):
        support, tp = sum(matrix[i]), matrix[i][i]
        predicted = sum(row[i] for row in matrix)
        selected = [row for row in accepted if row['label'] == label]
        per_class.append({'label': label, 'support': support, 'correct': tp,
                          'recall': tp / support if support else None,
                          'precision': tp / predicted if predicted else None,
                          'f1': 2 * tp / (support + predicted) if support + predicted else None,
                          'accepted': len(selected), 'accepted_errors': sum(r['predicted'] != label for r in selected)})
    present = [row for row in per_class if row['support']]
    correct = sum(r['label'] == r['predicted'] for r in rows)
    accepted_correct = sum(r['label'] == r['predicted'] for r in accepted)
    result.update(correct=correct, accuracy=correct / len(rows),
                  macro_f1_present=sum(r['f1'] for r in present) / len(present), labels=labels,
                  confusion=matrix, per_class=per_class, accepted_errors=len(accepted) - accepted_correct,
                  accepted_accuracy=accepted_correct / len(accepted) if accepted else None,
                  confusions=[{'truth': labels[i], 'predicted': labels[j], 'images': n}
                              for i, line in enumerate(matrix) for j, n in enumerate(line) if i != j and n])
    return result


def stratified(rows, labels, **kwargs):
    result = summarize(rows, labels, **kwargs)
    missing = []
    for row in rows:
        image_path = (ROOT / row['path']).resolve()
        if not image_path.is_relative_to(ROOT / 'data'):
            raise ValueError('Image reference outside declared repository data root')
        if not image_path.is_file():
            missing.append(row['path'])
    result['image_reference_audit'] = {'missing_paths': missing, 'check': 'filesystem attributes only; original bytes not reread'}
    for key, getter in [('by_source', source_of), ('by_declared_group', lambda r: source_of(r) + '::' + r['group']),
                        ('by_organ', lambda r: r.get('organ') or 'unrecorded'),
                        ('by_date', lambda r: r.get('capture_date') or r.get('date') or 'unrecorded'),
                        ('by_device', lambda r: r.get('device') or 'unrecorded')]:
        groups = defaultdict(list)
        for row in rows:
            groups[getter(row)].append(row)
        result[key] = {group: summarize(members, labels, **kwargs) for group, members in sorted(groups.items())}
    return result


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def csv_predictions(path):
    rows = read_csv(path)
    for row in rows:
        row['label'] = row.pop('true_label')
        row['predicted'] = row.pop('predicted_label')
        if row['accepted'] not in ('True', 'False'):
            raise ValueError('Invalid saved acceptance flag')
        row['accepted'] = row['accepted'] == 'True'
    return rows


def classification_diagnostics(config):
    output = {}
    for task in config['classification']:
        labels, cohorts = task['labels'], {}
        for cohort in task['cohorts']:
            path = bound(config, cohort['predictions'])
            rows = csv_predictions(path) if path.suffix == '.csv' else load(path)
            if len(rows) != cohort['expected_images']:
                raise ValueError('Unexpected cohort size')
            reference = read_csv(bound(config, cohort['reference_manifest']))
            if cohort.get('sources'):
                sources = read_csv(bound(config, cohort['sources']))
                source_index = {(r['path'], r['label'], r['group'], r['split']): r for r in sources}
                if len(source_index) != len(sources):
                    raise ValueError('Repeated source metadata identity')
                reference = [{**source_index[(r['path'], r['label'], r['group'], r['split'])], **r} for r in reference]
            reference = [r for r in reference if r['split'] == cohort['manifest_split']
                         and (not cohort.get('source') or source_of(r) == cohort['source'])]
            pairs = pair_exact(reference, rows)
            rows = [{**ref, **row} for ref, row in pairs]
            for row in rows:
                logits = json.loads(row['raw_logits']) if 'raw_logits' in row else row['logits']
                decision = policy(logits, labels, **cohort['policy'])
                if decision != (row['predicted'], row['accepted']):
                    raise ValueError('Saved decision disagrees with frozen policy/label order')
            cohorts[cohort['name']] = stratified(rows, labels, unknown=cohort.get('unknown', False))
        output[task['name']] = cohorts
    return output


def crop_diagnostics(config):
    import torch
    task = config['crop']
    data = torch.load(bound(config, task['logits']), map_location='cpu', weights_only=True)
    manifest = load(bound(config, task['manifest']))
    if len(data['rows']) != len(manifest):
        raise ValueError('Crop cache rows differ')
    for a, b in zip(data['rows'], manifest, strict=True):
        if identity(a) != identity(b) or a['role'] != b['role']:
            raise ValueError('Crop tensor ordering differs from manifest')
    result = {}
    for name, width in [('B0', 16), ('R20', 20)]:
        tensor = data[name]
        if tuple(tensor.shape) != (len(manifest), width):
            raise ValueError('Crop logit shape changed')
        cohorts = {}
        for role, expected in [('old_val', 749), ('rtx_descriptive', 60)]:
            if name == 'B0' and role == 'rtx_descriptive':
                continue
            rows = []
            for row, logits in zip(manifest, tensor.tolist(), strict=True):
                if row['role'] == role:
                    predicted, accepted = policy(logits, task['labels'][:width], **task['policy'])
                    rows.append({**row, 'predicted': predicted, 'accepted': accepted})
            if len(rows) != expected:
                raise ValueError('Crop cohort size changed')
            cohorts[role] = stratified(rows, task['labels'][:width])
        result[name] = cohorts
    result['B0']['legacy_policy_old_val'] = stratified(
        [{**r, 'predicted': policy(z, task['labels'][:16], **{**task['policy'], 'temperature': .9})[0],
          'accepted': policy(z, task['labels'][:16], **{**task['policy'], 'temperature': .9})[1]}
         for r, z in zip(manifest, data['B0'].tolist(), strict=True) if r['role'] == 'old_val'], task['labels'][:16])
    result.update(unknown_false_accept_rate=None, unknown_status='unmeasured; stress17 focal labels unadjudicated')
    return result


def detection_diagnostics(config):
    from scripts.carrot_disease.detection_metrics import coco_metrics, operating_point
    task = config['detection']
    rows = [r for r in load(bound(config, task['manifest'])) if r['split'] == 'val']
    if len(rows) != 197 or any(r['date'] != '21_09_24' for r in rows):
        raise ValueError('Carrot val whitelist changed')
    by_id = {r['id']: r for r in rows}
    allowed = load(bound(config, task['identity_lock']))['allowlist_val']
    if len(allowed) != len(rows) or {r['id'] for r in allowed} != set(by_id):
        raise ValueError('Carrot identity population mismatch')
    for row in allowed:
        if any(row[k] != by_id[row['id']][k] for k in ('path', 'sha256')):
            raise ValueError('Carrot path/SHA mismatch')
    result = {}
    for name, value in task['predictions'].items():
        predictions = load(bound(config, value))
        if len(predictions) != len(rows) or {p['image_id'] for p in predictions} != set(by_id):
            raise ValueError('Missing/duplicate/extra detection frame')
        indexed = {p['image_id']: p for p in predictions}
        ordered = [indexed[r['id']] for r in rows]
        result[name] = {'metrics': coco_metrics(bound(config, task['coco_val']), ordered, model_output_cap=100),
                        'fixed_score_050': operating_point(rows, ordered, .5),
                        'declared_dates': 1, 'verified_healthy_negative_images': 0,
                        'interpretation': 'Unmatched author boxes do not establish pathological false positives'}
    return result


def run(config_path, output):
    config = load(config_path)
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / 'docs' / 'local') or output.exists():
        raise ValueError('Use a new output directory under docs/local')
    verify_inputs(config)
    report = {'scope': 'Seen development evidence only; no new field acceptance',
              'images_decoded': 0, 'forward_passes': 0, 'training_steps': 0,
              'release_authorized': False, 'config_sha256': digest(config_path),
              'inputs_sha256': config['inputs_sha256'], 'classification': classification_diagnostics(config),
              'crop': crop_diagnostics(config), 'detection': detection_diagnostics(config)}
    report['unknown_evidence'] = {task['name']: ('saved unsupported-symptom cohort, not an independent field sample'
                                  if any(c.get('unknown') for c in task['cohorts']) else 'unmeasured; no reviewed saved unknown cohort')
                                  for task in config['classification']}
    verify_inputs(config)
    output.mkdir(parents=True)
    (output / 'diagnostics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({'report': str(output / 'diagnostics.json'), 'release_authorized': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.output)


if __name__ == '__main__':
    main()

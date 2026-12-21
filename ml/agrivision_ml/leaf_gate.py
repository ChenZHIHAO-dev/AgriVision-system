"""Opt-in, evidence-bound leaf routing; never certifies the three organ classes.

The loader's disabled path deliberately does not inspect optional metadata or
read sidecars. Deployment opt-in and loopback isolation belong to the caller.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re

import torch
from .review import has_accepted_reviewer


POINT = {'leaf_probability_min': .95, 'leaf_margin_min': .2, 'temperature': 1.}
SCOPE = 'selective_leaf_loopback_experimental'
ORGANS = {'leaf', 'edible_organ', 'whole_plant'}
SIDE_LIMIT = 4 * 1024 * 1024


def _fixed_point(value):
    return (isinstance(value, dict) and value == POINT
            and all(type(value[key]) in (int, float) for key in POINT))


def canonical_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _sha(value, name):
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('leaf_gate needs explicit SHA256: ' + name)
    return value


def _file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def organ_tensor_sha256(state):
    """Version1: sorted name/dtype/shape JSON+NUL, then contiguous CPU bytes."""
    result = hashlib.sha256()
    for name in ('organ_head.bias', 'organ_head.weight'):
        tensor = state[name]
        if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all():
            raise ValueError('Leaf gate needs finite saved organ tensors')
        tensor = tensor.detach().cpu().contiguous()
        result.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)],
                                 separators=(',', ':')).encode() + b'\0')
        result.update(tensor.view(torch.uint8).numpy().tobytes())
    return result.hexdigest()


def crop_gate_config(metadata):
    labels = metadata['labels']
    excluded = metadata.get('rejection_labels', [x for x in labels if x in {'other', 'unknown'}])
    if (not isinstance(excluded, list) or len(set(excluded)) != len(excluded)
            or not set(excluded) <= set(labels)):
        raise ValueError('Invalid leaf-gate crop rejection labels')
    result = {'labels': labels, 'temperature': metadata['temperature'],
              'threshold': metadata['threshold'], 'margin': metadata['margin'],
              'rejection_labels': excluded}
    for key in ('temperature', 'threshold', 'margin'):
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('Nonfinite leaf-gate crop point')
    if not result['temperature'] > 0 or not 0 < result['threshold'] < 1 or not 0 <= result['margin'] < 1:
        raise ValueError('Invalid leaf-gate crop point')
    return result


def _sidecar(bundle, declaration):
    if not isinstance(declaration, dict) or set(declaration) != {'file', 'sha256'}:
        raise ValueError('Leaf-gate sidecar needs exact relative file and SHA')
    name = declaration['file']
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError('Leaf-gate sidecar path must be bundle-relative')
    path = (bundle / name).resolve()
    if not path.is_relative_to(bundle) or path.suffix != '.json':
        raise ValueError('Leaf-gate sidecar escapes bundle or is not JSON')
    if not 0 < path.stat().st_size <= SIDE_LIMIT:
        raise ValueError('Leaf-gate sidecar exceeds its size bound')
    content = path.read_bytes()
    if len(content) > SIDE_LIMIT or hashlib.sha256(content).hexdigest() != _sha(declaration['sha256'], name):
        raise ValueError('Leaf-gate sidecar SHA mismatch')
    return json.loads(content)


@dataclass(frozen=True)
class LeafGateRuntime:
    labels: tuple
    organ_labels: tuple
    eligible_crop_labels: tuple
    crop_gate: dict
    ood: dict
    bindings: dict

    def allows_override(self, crop):
        return crop is None or crop in self.eligible_crop_labels

    @torch.inference_mode()
    def decision(self, crop_logits, organ_probabilities, ood):
        logits = torch.as_tensor(crop_logits, dtype=torch.float32).detach().cpu()
        organ = torch.as_tensor(organ_probabilities, dtype=torch.float32).detach().cpu()
        if logits.shape == (len(self.labels),):
            logits = logits[None]
        if (logits.shape != (1, len(self.labels)) or organ.shape != (len(self.organ_labels),)
                or not torch.isfinite(logits).all() or not torch.isfinite(organ).all()
                or torch.any(organ < 0) or torch.any(organ > 1)
                or abs(float(organ.sum()) - 1) > 1e-5):
            raise ValueError('Leaf gate needs finite complete crop logits and raw organ probabilities')
        probabilities = (logits / self.crop_gate['temperature']).softmax(1)[0]
        values, indices = probabilities.topk(2)
        crop = self.labels[int(indices[0])]
        crop_ok = (crop in self.eligible_crop_labels and crop not in self.crop_gate['rejection_labels']
                   and float(values[0]) >= self.crop_gate['threshold']
                   and float(values[0] - values[1]) >= self.crop_gate['margin'])
        leaf = self.organ_labels.index('leaf')
        other = max(float(organ[i]) for i in range(len(organ)) if i != leaf)
        organ_ok = float(organ[leaf]) >= POINT['leaf_probability_min'] and float(organ[leaf]) - other >= POINT['leaf_margin_min']
        ood_ok = False
        if isinstance(ood, dict) and ood.get('status') == 'calibrated':
            score, threshold = ood.get('score'), ood.get('threshold')
            if (type(score) not in (float, int) or not math.isfinite(score)
                    or type(threshold) not in (int, float) or threshold != self.ood['threshold'] or type(ood.get('rejected')) is not bool
                    or ood.get('method') != self.ood['method']
                    or ood.get('score_direction') != 'higher_is_unknown'
                    or ood['rejected'] != (score > threshold)):
                raise ValueError('Leaf-gate OOD evidence differs from bound calibrated runtime')
            ood_ok = not ood['rejected']
        return {'crop_id': crop, 'accepted': bool(crop_ok and organ_ok and ood_ok)}

    def apply(self, organ_context, crop_logits, organ_probabilities, ood, *, override=None):
        if not self.allows_override(override):
            return organ_context
        decision = self.decision(crop_logits, organ_probabilities, ood)
        if not decision['accepted'] or organ_context.get('organ_source') != 'model':
            return organ_context
        return {**organ_context, 'organ': 'leaf', 'organ_status': 'recognized'}


def _report_counts(report, runtime):
    rows, registry = report['rows'], report['expert_registry_snapshot']
    if (report.get('full_chain') is not True or report.get('m1_evidence_complete') is not True
            or not isinstance(rows, list) or len(rows) != 447 or not isinstance(registry, dict)):
        raise ValueError('Missing full-chain M1/actual-ready evidence is diagnostic only')
    ready = set()
    for crop, declaration in registry.items():
        if type(declaration.get('ready')) is not bool:
            raise ValueError('Explicit actual expert readiness required')
        if declaration['ready']:
            if not isinstance(declaration.get('version'), str) or not declaration['version']:
                raise ValueError('Ready expert version is missing')
            _sha(declaration.get('weights_sha256'), 'expert weights')
            _sha(declaration.get('metadata_sha256'), 'expert metadata')
            ready.add(crop)
    if not set(runtime.eligible_crop_labels) <= ready:
        raise ValueError('Selective leaf labels exceed the actual ready snapshot')
    counts = dict.fromkeys(('validation_images', 'truth_leaf_images', 'truth_nonleaf_images',
        'raw_nonleaf_to_leaf', 'supported_ready_truth_leaf_images', 'covered_supported_ready_truth_leaf_images',
        'routed_truth_leaf_images', 'routed_correct_expert_truth_leaf_images',
        'actual_routes', 'routed_wrong_expert', 'routed_nonleaf'), 0)
    ids, hashes, descriptors, failures = set(), set(), [], set()
    for row in rows:
        if (not isinstance(row.get('id'), str) or not row['id'] or row['id'] in ids
                or not isinstance(row.get('truth_crop'), str) or not row['truth_crop']
                or row.get('truth_organ') not in ORGANS or row.get('split') != 'val'
                or not row.get('group') or type(row.get('m1_pass')) is not bool):
            raise ValueError('Every predeclared validation row and truth must remain explicit')
        _sha(row.get('sha256'), 'validation image')
        if row['sha256'] in hashes:
            raise ValueError('A raw validation image was counted more than once')
        hashes.add(row['sha256'])
        ids.add(row['id'])
        descriptors.append([row[k] for k in ('id', 'sha256', 'group', 'split', 'truth_crop', 'truth_organ')])
        raw = torch.as_tensor(row['organ_logits'], dtype=torch.float32)
        if raw.shape != (len(runtime.organ_labels),) or not torch.isfinite(raw).all():
            raise ValueError('Invalid raw organ validation logits')
        probabilities = raw.softmax(0)
        decision = runtime.decision(row['crop_logits'], probabilities, row.get('ood'))
        crop = decision['crop_id']
        routed = decision['accepted'] and row['m1_pass'] and crop in ready
        if type(row.get('routed')) is not bool or row['routed'] != routed or row.get('expert_crop') != (crop if routed else None):
            raise ValueError('Report route differs from the real fixed joint predicate')
        leaf = row['truth_organ'] == 'leaf'
        supported = leaf and row['truth_crop'] in ready and row['truth_crop'] in runtime.eligible_crop_labels
        raw_wrong = not leaf and runtime.organ_labels[int(probabilities.argmax())] == 'leaf'
        if raw_wrong:
            failures.add(row['id'])
        increments = {'validation_images': 1, 'truth_leaf_images': leaf, 'truth_nonleaf_images': not leaf,
            'raw_nonleaf_to_leaf': raw_wrong, 'supported_ready_truth_leaf_images': supported,
            'covered_supported_ready_truth_leaf_images': supported and routed,
            'routed_truth_leaf_images': routed and leaf,
            'routed_correct_expert_truth_leaf_images': routed and leaf and crop == row['truth_crop'],
            'actual_routes': routed, 'routed_wrong_expert': routed and crop != row['truth_crop'],
            'routed_nonleaf': routed and not leaf}
        for key, value in increments.items():
            counts[key] += int(value)
    bindings = report['bindings']
    if (bindings['validation_row_identity_sha256'] != canonical_sha256(descriptors)
            or bindings['expert_registry_snapshot_sha256'] != canonical_sha256(registry)):
        raise ValueError('Leaf-gate validation membership or actual registry snapshot changed')
    cohort = report['cohort']
    if (cohort['images'] != counts['validation_images'] or counts['truth_nonleaf_images'] != 36
            or counts['raw_nonleaf_to_leaf'] != 1 or cohort['nonleaf_images'] != counts['truth_nonleaf_images']
            or cohort['raw_nonleaf_to_leaf'] != counts['raw_nonleaf_to_leaf']
            or not isinstance(cohort.get('retained_counterexample_ids'), list)
            or len(cohort['retained_counterexample_ids']) != len(failures)
            or set(cohort['retained_counterexample_ids']) != failures
            or counts != report.get('counts')):
        raise ValueError('Partial or inconsistent leaf-gate cohort/counters')
    if (counts['routed_nonleaf'] or not counts['supported_ready_truth_leaf_images']
            or not counts['routed_truth_leaf_images'] or not counts['actual_routes']
            or counts['covered_supported_ready_truth_leaf_images'] / counts['supported_ready_truth_leaf_images'] < .60
            or counts['routed_correct_expert_truth_leaf_images'] / counts['routed_truth_leaf_images'] < .90
            or counts['routed_wrong_expert'] / counts['actual_routes'] > .05):
        raise ValueError('Fixed selective leaf routing acceptance policy failed')
    return counts


def load_leaf_gate(bundle, metadata, state, *, allow_experimental_leaf_gate=False):
    """Opt-in false is a no-op even when optional metadata/sidecars are invalid."""
    if allow_experimental_leaf_gate is False:
        return None
    if allow_experimental_leaf_gate is not True:
        raise ValueError('Leaf-gate opt-in must be an explicit boolean')
    config = metadata.get('leaf_gate')
    if config is None:
        return None
    if (not isinstance(config, dict) or config.get('schema_version') != 1 or config.get('scope') != SCOPE
            or config.get('validated') is not True or config.get('calibration_split') != 'val'
            or not _fixed_point(config.get('operating_point')) or metadata.get('task') != 'crop_identification'
            or metadata.get('experimental') is not True or metadata.get('field_verified') is not False
            or metadata.get('validated') is not False):
        raise ValueError('Invalid selective loopback leaf-gate contract/point')
    organ = metadata['organ_head']
    labels, organ_labels = metadata['labels'], organ['labels']
    dimension = organ['in_features']
    if (organ.get('validated') is not False or organ.get('development_only') is not True
            or organ.get('quality_gate_passed') is not False
            or type(organ.get('temperature')) not in (int, float) or organ['temperature'] != 1.
            or len(set(labels)) != len(labels) or len(labels) < 2 or len(organ_labels) != 3 or set(organ_labels) != ORGANS
            or type(dimension) is not int or dimension < 1
            or config.get('organ_labels') != organ_labels or config.get('feature_layer') != organ['feature_layer']
            or config.get('in_features') != dimension
            or tuple(state['organ_head.weight'].shape) != (3, dimension)
            or tuple(state['organ_head.bias'].shape) != (3,)
            or tuple(state['head.weight'].shape) != (len(labels), dimension)):
        raise ValueError('Selective leaf gate cannot alter original organ flags or feature coordinates')
    eligible = config.get('eligible_crop_labels')
    crop_gate = crop_gate_config(metadata)
    if (not isinstance(eligible, list) or not eligible or len(set(eligible)) != len(eligible)
            or not set(eligible) <= set(labels) - set(crop_gate['rejection_labels'])):
        raise ValueError('Selective leaf eligible labels must exclude crop rejection labels')
    bundle = Path(bundle).resolve()
    weights = _file_sha(bundle / 'weights.pt')
    if weights != _sha(metadata.get('weights_sha256'), 'metadata weights') or config.get('model_weights_sha256') != weights:
        raise ValueError('Selective leaf whole-model weights binding differs')
    organ_sha = organ_tensor_sha256(state)
    ood = metadata.get('ood')
    if (not isinstance(ood, dict) or ood.get('method') not in {'msp', 'energy', 'knn', 'vim'}
            or ood.get('calibrated') is not True or ood.get('calibration_split') != 'val'
            or type(ood.get('threshold')) not in (int, float) or not math.isfinite(ood['threshold'])
            or ood.get('score_direction') != 'higher_is_unknown' or ood.get('model_weights_sha256') != weights):
        raise ValueError('Selective leaf gate requires actual bound calibrated crop OOD')
    bindings = {'model_weights_sha256': weights, 'organ_tensor_sha256': organ_sha,
        'organ_labels': organ_labels, 'feature_layer': organ['feature_layer'], 'in_features': dimension,
        'validation_manifest_sha256': _sha(organ.get('validation_manifest_sha256'), 'organ validation manifest'),
        'crop_gate_sha256': canonical_sha256(crop_gate), 'ood_config_sha256': canonical_sha256(ood),
        'eligible_crop_labels': eligible}
    for key in ('organ_tensor_sha256', 'crop_gate_sha256', 'ood_config_sha256'):
        if config.get(key) != bindings[key]:
            raise ValueError('Selective leaf metadata binding differs: ' + key)
    report, approval = _sidecar(bundle, config['validation']), _sidecar(bundle, config['approval'])
    if (report.get('schema_version') != 1 or report.get('scope') != 'selective_leaf_routing_development_validation'
            or not _fixed_point(report.get('operating_point')) or not isinstance(report.get('bindings'), dict)
            or any(report['bindings'].get(k) != v for k, v in bindings.items())):
        raise ValueError('Selective leaf report/model/point bindings differ')
    for key in ('feature_cache_sha256', 'selection_lock_sha256', 'm1_implementation_sha256',
                'validation_row_identity_sha256', 'expert_registry_snapshot_sha256'):
        _sha(report['bindings'].get(key), key)
    if (not has_accepted_reviewer(approval)
            or approval.get('decision') not in {'approved', 'conditionally_approved'}
            or approval.get('conditions_satisfied') is not True
            or approval.get('scope') != 'selective_leaf_routing_validation'
            or approval.get('report_sha256') != config['validation']['sha256']
            or approval.get('bindings') != report['bindings'] or approval.get('cohort') != report.get('cohort')
            or not _fixed_point(approval.get('operating_point'))):
        raise ValueError('Exact independent selective leaf report approval required')
    runtime = LeafGateRuntime(tuple(labels), tuple(organ_labels), tuple(eligible), crop_gate, ood, report['bindings'])
    _report_counts(report, runtime)
    return runtime

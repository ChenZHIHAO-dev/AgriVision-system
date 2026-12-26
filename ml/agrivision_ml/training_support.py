"""Frozen class coordinates must survive actual train filtering, before costly work."""
from collections import Counter
import json
import sys
from numbers import Integral


class TrainingSupportError(ValueError):
    def __init__(self, report):
        self.report = report
        super().__init__('Training class support rejected: ' + json.dumps(report, ensure_ascii=False))


def require_class_counts(expected_labels, counts, *, context='training', reason=None):
    expected = list(expected_labels)
    invalid = (not expected or any(not isinstance(v, str) or not v.strip() for v in expected))
    if not invalid:
        invalid = len(set(expected)) != len(expected)
    invalid_counts = any(not isinstance(k, str) or type(v) is not int or v < 0
                         for k, v in counts.items())
    actual = sorted(k for k, v in counts.items()
                    if isinstance(k, str) and type(v) is int and v > 0)
    safe_expected = [k for k in expected if isinstance(k, str)]
    report = {'context': context, 'expected': expected, 'actual': actual,
              'missing': [k for k in safe_expected if k not in actual],
              'unexpected': [k for k in actual if k not in safe_expected],
              'counts': {k: counts.get(k, 0) for k in dict.fromkeys([*safe_expected, *actual])}}
    if invalid or invalid_counts or reason or report['missing'] or report['unexpected']:
        report['reason'] = reason or ('invalid_expected_labels' if invalid else
                                     'invalid_counts' if invalid_counts else 'class_support_mismatch')
        raise TrainingSupportError(report)
    print(json.dumps({'training_support':report},ensure_ascii=False), file=sys.stderr, flush=True)
    return report


def require_training_support(rows, expected_labels, *, context='training', train_only=False):
    rows = list(rows)
    counts = Counter(row.get('label','<missing-label>') for row in rows if row.get('split') == 'train')
    reason = 'non_training_rows_in_training_input' if train_only and any(row.get('split')!='train' for row in rows) else None
    return require_class_counts(expected_labels,counts,context=context,reason=reason)


def require_index_support(targets, classes, *, context='head fitting'):
    values = list(targets)
    if type(classes) is not int or classes < 1:
        raise TrainingSupportError({'context':context,'expected':[],'actual':[], 'missing':[],
                                    'unexpected':[],'counts':{},'reason':'invalid_frozen_class_count'})
    invalid = any(isinstance(v,bool) or not isinstance(v,Integral) for v in values)
    counts = Counter(str(int(v)) for v in values if not isinstance(v,bool) and isinstance(v,Integral))
    return require_class_counts([str(i) for i in range(classes)],counts,context=context,
                                reason='invalid_training_target_indices' if invalid else None)

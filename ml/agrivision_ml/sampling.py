"""训练清单的采样计划；重复抽取原图不会增加独立采集组。"""
from collections import Counter
import math


MODES = ("shuffle", "class", "class-group")


def damp_group_weights(rows, weights, *, power, max_ratio, cell_fields):
    """Preserve each train cell's mass while bounding its row-weight ratio."""
    if (isinstance(power, bool) or not isinstance(power, (int, float))
            or not math.isfinite(power) or not 0 <= power <= 1
            or isinstance(max_ratio, bool) or not isinstance(max_ratio, (int, float))
            or not math.isfinite(max_ratio) or max_ratio < 1):
        raise ValueError("Group damping needs power in [0,1] and max_ratio >= 1")
    if (not rows or len(rows) != len(weights) or not cell_fields
            or any(r.get('split') != 'train' or not r.get('group')
                   or any(not r.get(k) for k in cell_fields) for r in rows)
            or any(isinstance(w, bool) or not math.isfinite(w) or w < 0 for w in weights)):
        raise ValueError("Group damping needs finite train weights and explicit cells/groups")
    cells = {}
    for index, row in enumerate(rows):
        cells.setdefault(tuple(row[k] for k in cell_fields), []).append(index)
    result = [0.] * len(rows)
    diagnostics = []
    for cell, indices in cells.items():
        mass = sum(weights[i] for i in indices)
        groups = Counter(rows[i]['group'] for i in indices)
        raw = [groups[rows[i]['group']] ** -power for i in indices]
        limit = min(raw) * max_ratio
        raw = [min(w, limit) for w in raw]
        total = sum(raw)
        for index, value in zip(indices, raw):
            result[index] = mass * value / total
        diagnostics.append({'cell': dict(zip(cell_fields, cell)), 'images': len(indices),
                            'groups': len(groups), 'mass': mass,
                            'within_cell_max_min_ratio': max(raw) / min(raw)})
    return result, {'power': power, 'max_row_weight_ratio': max_ratio,
                    'cell_fields': list(cell_fields), 'cells': diagnostics,
                    'scope': 'Train only; preserve cell mass, clip n_group**(-power) at max_ratio times its cell minimum.'}


def sampling_plan(rows, labels, mode="shuffle", class_weight_power=None):
    """返回逐行权重与可序列化说明；只接受 train 行，不读图或修改清单。

    class 按类别等概率，class-group 再在类内按声明的组等概率。
    两者都是有放回抽样的期望比例，不保证单批或单轮严格相等。
    """
    if mode not in MODES:
        raise ValueError(f"Unknown sampling mode: {mode}")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("Sampling requires distinct configured labels")
    if any(row.get("split") != "train" for row in rows):
        raise ValueError("Sampling accepts train rows only")
    if any(row["label"] not in labels for row in rows):
        raise ValueError("Sampling rows contain unknown labels")
    counts = Counter(row["label"] for row in rows)
    if any(not counts[label] for label in labels):
        raise ValueError("Every class needs training images")
    groups = {label: set() for label in labels}
    group_frames = Counter()
    missing = Counter()
    for row in rows:
        label, group = row["label"], row.get("group")
        if not group or not group.strip():
            missing[label] += 1
        else:
            groups[label].add(group)
            group_frames[label, group] += 1
    if mode == "class-group" and missing:
        raise ValueError("class-group sampling requires nonempty group IDs")
    power = (1.0 if mode == "shuffle" else 0.0) if class_weight_power is None else class_weight_power
    if not math.isfinite(power) or power < 0:
        raise ValueError("class_weight_power must be finite and nonnegative")
    weights = []
    for row in rows:
        label = row["label"]
        if mode == "shuffle":
            weight = 1.0
        elif mode == "class":
            weight = 1.0 / counts[label]
        else:
            weight = 1.0 / (len(groups[label]) * group_frames[label, row["group"]])
        weights.append(weight)
    mass = Counter()
    for row, weight in zip(rows, weights):
        mass[row["label"]] += weight
    total = sum(weights)
    plan = {
        "mode": mode, "replacement": mode != "shuffle", "draws_per_epoch": len(rows),
        "class_weight_power": power,
        "class_loss_weights": {label: (len(rows) / (len(labels) * counts[label])) ** power for label in labels},
        "class_support": {label: {
            "images": counts[label], "declared_groups": len(groups[label]),
            "images_without_group": missing[label],
        } for label in labels},
        "classes_with_fewer_than_three_declared_groups": {
            label: len(groups[label]) for label in labels if len(groups[label]) < 3
        },
        "expected_class_probability": {label: mass[label] / total for label in labels},
        "scope": "Train only; repeated draws and online augmentation are not new images or independent groups. Declared groups require source review; small group counts remain a data limitation.",
    }
    return weights, plan

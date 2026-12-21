"""训练清单的采样计划；重复抽取原图不会增加独立采集组。"""
from collections import Counter
import math
import random


MODES = ("shuffle", "class", "class-group")

# 曝光上限规则只在 sampling_plan 的 exposure 参数显式给出时启用；缺省的三个模式保持原行为。
EXPOSURE_KEYS = ("power", "max_ratio", "max_image_draws_per_epoch", "max_group_draws_per_epoch")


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


def _bounded_split(targets, budget, caps):
    """按目标比例分配预算；超过上限的项固定在上限，余量再分给其余项。

    返回每项的分配额和分不出去的余量。所有项都到上限时余量为正。
    """
    allocation = [0.] * len(targets)
    active = [index for index, cap in enumerate(caps) if cap > 0]
    remaining = float(budget)
    while active and remaining > 1e-9:
        total = sum(targets[index] for index in active)
        if total <= 0:
            break
        scale = remaining / total
        pinned = [index for index in active if targets[index] * scale > caps[index]]
        if not pinned:
            for index in active:
                allocation[index] = targets[index] * scale
            remaining = 0.
            break
        for index in pinned:
            allocation[index] = caps[index]
            remaining -= caps[index]
        active = [index for index in active if index not in pinned]
    return allocation, max(remaining, 0.)


def _integer_split(values):
    """最大余数法取整，各项之和为四舍五入后的总和；平局时下标靠前的优先。"""
    result = [int(math.floor(value)) for value in values]
    order = sorted(range(len(values)), key=lambda index: (math.floor(values[index]) - values[index], index))
    for index in order[:int(round(sum(values))) - sum(result)]:
        result[index] += 1
    return result


def exposure_plan(rows, labels, *, power, max_ratio, max_image_draws_per_epoch, max_group_draws_per_epoch):
    """返回每行每轮的期望抽取次数和说明。

    每轮抽取次数等于训练行数，先在类别间平均分配。类内只在该类出现的来源之间分配，
    份额与各来源的独立组数成正比，极小的来源没有保底。来源内沿用组内阻尼。
    超过单图或单组上限的部分分给同类其他组，分不出去的少抽并记录。
    """
    if (any(isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (max_image_draws_per_epoch, max_group_draws_per_epoch))
            or max_group_draws_per_epoch < max_image_draws_per_epoch):
        raise ValueError("Exposure caps need integer per-epoch draws, the group cap at least the image cap")
    if any(not isinstance(row.get("source"), str) or not row["source"].strip() for row in rows):
        raise ValueError("Exposure caps require an explicit source on every train row")
    owners = {}
    for row in rows:
        if row["group"] in owners and owners[row["group"]] != (row["label"], row["source"]):
            raise ValueError("Exposure caps require each group to belong to one class and one source")
        owners[row["group"]] = (row["label"], row["source"])
    weights, cells, budgets, reduced = [0.] * len(rows), [], {}, {}
    for position, label in enumerate(labels):
        budget = len(rows) // len(labels) + int(position < len(rows) % len(labels))
        budgets[label] = budget
        indices = [index for index, row in enumerate(rows) if row["label"] == label]
        sources = sorted({rows[index]["source"] for index in indices})
        groups = {}
        for source in sources:
            members = [index for index in indices if rows[index]["source"] == source]
            damped, _ = damp_group_weights([rows[index] for index in members], [1.] * len(members),
                power=power, max_ratio=max_ratio, cell_fields=("label", "source"))
            bucket = {}
            for index, weight in zip(members, damped):
                bucket.setdefault(rows[index]["group"], []).append((index, weight / sum(damped)))
            groups[source] = bucket
        effective = {source: len(bucket) for source, bucket in groups.items()}
        shares = {source: budget * effective[source] / sum(effective.values()) for source in sources}
        records = [{"source": source, "items": items, "allocated": 0.,
                    "target": shares[source] * sum(weight for _, weight in items)}
                   for source in sources for items in groups[source].values()]
        caps = [min(max_group_draws_per_epoch, len(record["items"]) * max_image_draws_per_epoch) for record in records]
        allocation, leftover = _bounded_split([record["target"] for record in records], budget, caps)
        for record, amount, cap in zip(records, allocation, caps):
            record["allocated"] = min(amount, cap)
            if amount > 0:
                within, _ = _bounded_split([weight for _, weight in record["items"]], amount,
                                           [max_image_draws_per_epoch] * len(record["items"]))
                for (index, _), value in zip(record["items"], within):
                    weights[index] = value
        reduced[label] = leftover
        for source in sources:
            owned = [record for record in records if record["source"] == source]
            cells.append({
                "label": label, "source": source, "images": sum(len(record["items"]) for record in owned),
                "effective_groups": len(owned), "budget_draws": shares[source],
                # 该来源该类别每轮最多被抽取的次数：各组上限之和。
                "max_draws_per_epoch": sum(min(max_group_draws_per_epoch,
                    len(record["items"]) * max_image_draws_per_epoch) for record in owned),
                "allocated_draws": sum(record["allocated"] for record in owned),
                "max_draws_per_image": max_image_draws_per_epoch,
                "max_draws_per_group": max_group_draws_per_epoch,
            })
    return weights, {"exposure": {
        "power": power, "max_ratio": max_ratio,
        "max_image_draws_per_epoch": max_image_draws_per_epoch,
        "max_group_draws_per_epoch": max_group_draws_per_epoch,
        "rule": "Equal class budget per epoch; within a class, sources share in proportion to their independent "
                "group count with no floor for tiny sources; damped group weights within each source; draws above "
                "the per-image or per-group cap go to other groups of the same class, and whatever cannot be "
                "placed is not drawn and is recorded.",
        "class_budget": budgets, "reduced_draws": reduced, "cells": cells,
        "scope": "Train only; the caps hold for every epoch. Repeated draws are not new images or independent groups.",
    }}


class ExposureSampler:
    """每轮给出一份抽取下标；单图和单组的实际抽取次数不超过上限。

    输入是 exposure_plan 的期望抽取次数。每类先按组取整，组内再按图片取整，
    所以每轮的抽取总数和类别构成固定；随机种子决定哪张图片多抽一次以及抽取顺序。
    """

    def __init__(self, weights, rows, *, max_image_draws, max_group_draws, seed):
        self.weights, self.image_cap, self.seed = list(weights), max_image_draws, seed
        self.epoch = 0
        classes = {}
        for index, row in enumerate(rows):
            classes.setdefault(row["label"], []).append(index)
        self.groups = []
        for indices in classes.values():
            members = {}
            for index in indices:
                members.setdefault(rows[index]["group"], []).append(index)
            counts = _integer_split([sum(self.weights[index] for index in group) for group in members.values()])
            if any(count > min(max_group_draws, len(group) * max_image_draws)
                   for count, group in zip(counts, members.values())):
                raise ValueError("Exposure sampler weights exceed the configured caps")
            self.groups.extend((group, count) for group, count in zip(members.values(), counts) if count)
        self.total = sum(count for _, count in self.groups)

    def __len__(self):
        return self.total

    def __iter__(self):
        rng = random.Random(f"{self.seed}:{self.epoch}")
        self.epoch += 1
        draws = []
        for members, count in self.groups:
            allocation, _ = _bounded_split([self.weights[index] for index in members], count,
                                           [self.image_cap] * len(members))
            rounded = [int(math.floor(value)) for value in allocation]
            fractions = [value - base for value, base in zip(allocation, rounded)]
            extra, total = count - sum(rounded), sum(fractions)
            positions = sorted(rng.uniform(0, total) for _ in range(extra))
            running, position = 0., 0
            for slot, fraction in enumerate(fractions):
                running += fraction
                while position < extra and positions[position] <= running:
                    rounded[slot] += 1
                    position += 1
            while position < extra:  # 浮点误差使个别位置落到末尾之外
                slot = rng.choice([index for index, fraction in enumerate(fractions) if fraction > 0])
                rounded[slot] += 1
                position += 1
            draws.extend(index for index, times in zip(members, rounded) for _ in range(times))
        rng.shuffle(draws)
        return iter(draws)


def sampling_plan(rows, labels, mode="shuffle", class_weight_power=None, *, exposure=None):
    """返回逐行权重与可序列化说明；只接受 train 行，不读图或修改清单。

    class 按类别等概率，class-group 再在类内按声明的组等概率。
    两者都是有放回抽样的期望比例，不保证单批或单轮严格相等。
    exposure 显式给出时改用曝光上限规则，见 exposure_plan。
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
    if exposure is not None and (mode != "class-group" or power != 0):
        raise ValueError("Exposure caps need class-group sampling and uniform class loss (class_weight_power 0)")
    if exposure is not None and (not isinstance(exposure, dict) or set(exposure) != set(EXPOSURE_KEYS)):
        raise ValueError(f"Exposure caps need exactly these fields: {', '.join(EXPOSURE_KEYS)}")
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
    if exposure is not None:
        weights, caps = exposure_plan(rows, labels, **exposure)
        total = sum(weights)
        plan.update(caps, replacement=True, sampler="capped-exposure", draws_per_epoch=int(round(total)))
        plan["expected_class_probability"] = {
            label: sum(weight for row, weight in zip(rows, weights) if row["label"] == label) / total
            for label in labels}
    return weights, plan

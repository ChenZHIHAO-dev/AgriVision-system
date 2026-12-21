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


def _plan_cells(rows, indices, budget, *, power, max_ratio):
    """一个类别内的来源份额和每张图片的目标抽取次数。

    来源份额与各来源的保守组数成正比；一个组同时出现在两个来源时，在两个来源里各算一个组，不证明真实独立性。
    来源内沿用组内阻尼，所以每张图片的目标是：来源份额 × 组内阻尼份额。
    """
    sources = sorted({rows[index]["source"] for index in indices})
    target = {}
    for source in sources:
        members = [index for index in indices if rows[index]["source"] == source]
        damped, _ = damp_group_weights([rows[index] for index in members], [1.] * len(members),
            power=power, max_ratio=max_ratio, cell_fields=("label", "source"))
        for index, weight in zip(members, damped):
            target[index] = weight / sum(damped)
    effective = {source: len({rows[index]["group"] for index in indices if rows[index]["source"] == source})
                 for source in sources}
    shares = {source: budget * effective[source] / sum(effective.values()) for source in sources}
    for index in indices:
        target[index] *= shares[rows[index]["source"]]
    return shares, effective, target


def exposure_plan(rows, labels, *, power, max_ratio, max_image_draws_per_epoch, max_group_draws_per_epoch):
    """返回每行每轮的期望抽取次数和说明。

    每轮抽取次数先在类别间平均分配。类内的上限单位是“类别加组”：同一个类别、同一个组的图片
    先跨来源合并，容量为 min(组上限, 该组图片总数 × 单图上限)，再按来源份额分到各来源的图片。
    一个组可以含有多个类别，上限在各类别内分别计算。超过容量的部分分给同类其他组，
    分不出去的少抽并记录。
    """
    if (any(isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (max_image_draws_per_epoch, max_group_draws_per_epoch))
            or max_group_draws_per_epoch < max_image_draws_per_epoch):
        raise ValueError("Exposure caps need integer per-epoch draws, the group cap at least the image cap")
    if any(not isinstance(row.get("source"), str) or not row["source"].strip() for row in rows):
        raise ValueError("Exposure caps require an explicit source on every train row")
    weights, cells, units, budgets, reduced = [0.] * len(rows), [], [], {}, {}
    for position, label in enumerate(labels):
        budget = len(rows) // len(labels) + int(position < len(rows) % len(labels))
        budgets[label] = budget
        indices = [index for index, row in enumerate(rows) if row["label"] == label]
        shares, effective, target = _plan_cells(rows, indices, budget, power=power, max_ratio=max_ratio)
        merged = {}
        for index in indices:
            merged.setdefault(rows[index]["group"], []).append(index)
        records = [{"group": group, "items": items, "allocated": 0., "target": sum(target[index] for index in items)}
                   for group, items in merged.items()]
        caps = [min(max_group_draws_per_epoch, len(record["items"]) * max_image_draws_per_epoch) for record in records]
        allocation, leftover = _bounded_split([record["target"] for record in records], budget, caps)
        for record, amount, cap in zip(records, allocation, caps):
            record["allocated"] = min(amount, cap)
            if amount > 0:
                within, _ = _bounded_split([target[index] for index in record["items"]], amount,
                                           [max_image_draws_per_epoch] * len(record["items"]))
                for index, value in zip(record["items"], within):
                    weights[index] = value
        reduced[label] = leftover
        units.extend({
            "label": label, "group": record["group"], "images": len(record["items"]),
            "sources": sorted({rows[index]["source"] for index in record["items"]}),
            "budget_draws": record["target"], "max_draws_per_epoch": cap, "allocated_draws": record["allocated"],
            # 该组这一轮少抽的次数：按份额应抽而受上限约束没有抽的部分。
            "short_draws": max(record["target"] - record["allocated"], 0.),
        } for record, cap in zip(records, caps))
        for source in sorted(shares):
            owned = [index for index in indices if rows[index]["source"] == source]
            present = [cap for record, cap in zip(records, caps)
                       if source in {rows[index]["source"] for index in record["items"]}]
            cells.append({
                "label": label, "source": source, "images": len(owned), "effective_groups": effective[source],
                "budget_draws": shares[source],
                # 该来源该类别每轮最多被抽取的次数：在该来源出现的各个组的上限之和。
                # 跨来源的组在它出现的每个来源里各计一次，所以各来源的上限不能相加。
                "max_draws_per_epoch": sum(present),
                "allocated_draws": sum(weights[index] for index in owned),
                "max_draws_per_image": max_image_draws_per_epoch,
                "max_draws_per_group": max_group_draws_per_epoch,
            })
        for record, cap in zip(records, caps):
            if any(weights[index] > max_image_draws_per_epoch + 1e-9 for index in record["items"]) \
                    or sum(weights[index] for index in record["items"]) > cap + 1e-9:
                raise AssertionError("Exposure plan exceeds a configured cap")
    return weights, {"exposure": {
        "power": power, "max_ratio": max_ratio,
        "max_image_draws_per_epoch": max_image_draws_per_epoch,
        "max_group_draws_per_epoch": max_group_draws_per_epoch,
        "rule": "Equal class budget per epoch; within a class the cap unit is the group merged across sources "
                "(capacity min(group cap, images in the class-group times the image cap)), whose draws go to the "
                "sources in proportion to their conservative group count with no floor for tiny sources, damped "
                "within each source; draws above the per-image or per-group cap go to other groups of the same "
                "class, and whatever cannot be placed is not drawn and is recorded.",
        "class_budget": budgets, "reduced_draws": reduced, "cells": cells, "units": units,
        "scope": "Train only; the caps hold for every epoch. Repeated draws are not new images or independent groups.",
    }}


class ExposureSampler:
    """每轮给出一份抽取下标；单图和单组的实际抽取次数不超过上限。

    分组方式与 exposure_plan 相同：先按类别，再把同一类别、同一组的图片跨来源合并成一个单位。
    每个单位每轮的次数取整后保持总量，单位内用无放回的等距取整分到各张图片：
    先打乱图片顺序，再用一个随机偏移做步长为 1 的等距取整，所以每张图片的次数只会是
    期望次数向下或向上取整，不会因为小数余数而超出上限。随机种子决定打乱顺序和偏移。
    """

    def __init__(self, weights, rows, *, max_image_draws, max_group_draws, seed):
        self.weights, self.image_cap, self.group_cap, self.seed = list(weights), max_image_draws, max_group_draws, seed
        self.epoch = 0
        classes = {}
        for index, row in enumerate(rows):
            classes.setdefault(row["label"], []).append(index)
        self.units = []
        for indices in classes.values():
            merged = {}
            for index in indices:
                merged.setdefault(rows[index]["group"], []).append(index)
            counts = _integer_split([sum(self.weights[index] for index in group) for group in merged.values()])
            for group, count in zip(merged.values(), counts):
                if count > min(max_group_draws, len(group) * max_image_draws):
                    raise ValueError("Exposure sampler weights exceed the configured caps")
                if count:
                    self.units.append((group, count))
        self.total = sum(count for _, count in self.units)

    def __len__(self):
        return self.total

    def __iter__(self):
        rng = random.Random(f"{self.seed}:{self.epoch}")
        self.epoch += 1
        draws = []
        for members, count in self.units:
            allocation, _ = _bounded_split([self.weights[index] for index in members], count,
                                           [self.image_cap] * len(members))
            rounded = systematic_rounding(allocation, rng)
            draws.extend(index for index, times in zip(members, rounded) for _ in range(times))
        rng.shuffle(draws)
        return iter(draws)


def systematic_rounding(values, rng):
    """保持总量的取整：每项取向下或向上取整，随机决定哪些项向上。

    先打乱各项的顺序，再取一个 [0, 1) 内的随机偏移，沿累计和每前进 1 取一次向上取整。
    总和是整数时取整后的总和不变；某一项不会拿到超过它小数部分的额外次数。
    """
    order = list(range(len(values)))
    rng.shuffle(order)
    offset, running, rounded = rng.random(), 0., [0] * len(values)
    for index in order:
        before, running = running, running + values[index]
        rounded[index] = math.floor(running + offset + 1e-9) - math.floor(before + offset + 1e-9)
    return rounded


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

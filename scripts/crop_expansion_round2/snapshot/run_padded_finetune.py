"""Round-2 continual crop fine-tuning. All artifacts stay outside active model bundles.

The predeclared recipes select epochs on development validation only. Frozen final
predictions are produced by the separate `report` command after both runs finish.
"""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, str(Path.cwd()))
from ml.agrivision_ml.model import build_model, classification_head
from ml.agrivision_ml.train import Images, read_manifest, metrics
from ml.agrivision_ml.experiment_report import save_confusion

BASE = Path('artifacts/experiments/crop-expansion/round2')
ACTIVE = Path('artifacts/models/crop-identification')
RECIPES = {
    'dinov2-padded-retain-ft': {
        'architecture': 'dinov2_vitb14_reg4', 'input_size': 224, 'batch_size': 8,
        'initial_bundle': str(ACTIVE), 'epochs': 12, 'backbone_lr': 3e-6,
    },
}

COMMON = {
    'distillation_normalization': 'full16 logits, old14 teacher probabilities padded with 2 zero columns; old-class training samples only',
    'design_origin': 'validation-informed retention ablation; A old-class val errors included 11 new-column predictions at selected epoch3; final779 not viewed',
    'seed': 42, 'head_warmup_epochs': 1, 'head_warmup_lr': 3e-4,
    'head_multiplier_after_warmup': 10, 'patience': 4,
    'optimizer': 'AdamW', 'weight_decay': .01, 'label_smoothing': .03,
    'precision': 'bf16', 'resize': 'letterbox', 'augmentation': 'light',
    'distillation_temperature': 2., 'distillation_weight': .5,
    'teacher_bundle': str(ACTIVE),
    'teacher_resize_for_convnext': 'bilinear normalized 320 tensor -> 224; align_corners=False',
    'sampler': 'equal class -> equal source -> equal observation group -> equal image',
    'samples_per_epoch': 'number of train images; replacement=True; no inverse-frequency loss',
    'selection': 'development val 16-class Macro-F1 only; best eligible epoch must unfreeze full backbone',
    'final_holdout_policy': 'original 779 only once per fixed candidate after all training; reporting only, never selection',
    'release': 'development_only; no active weights or registry replacement',
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def csv_rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def enrich(rows, sources):
    index = {row['path']: row for row in csv_rows(sources)} if sources else {}
    return [{**index.get(row['path'], {}), **row} for row in rows]


def sampling_weights(rows):
    # A photograph-heavy specimen or one large new source cannot dominate a class.
    source_groups = defaultdict(lambda: defaultdict(set))
    group_counts = Counter()
    for row in rows:
        key = (row['label'], row.get('source') or row.get('dataset') or 'unspecified', row['group'])
        source_groups[key[0]][key[1]].add(key[2])
        group_counts[key] += 1
    weights = []
    for row in rows:
        label, source, group = row['label'], row.get('source') or row.get('dataset') or 'unspecified', row['group']
        weights.append(1. / (len(source_groups[label]) * len(source_groups[label][source]) * group_counts[label, source, group]))
    return torch.tensor(weights, dtype=torch.double)


def assert_isolated(rows, frozen):
    # Test rows in the development manifest are excluded too: a new external
    # final is not inferred merely by naming a split `test`.
    frozen_ids = {kind: {row[kind] for row in frozen} for kind in ('path', 'sha256', 'group')}
    for kind in frozen_ids:
        overlap = frozen_ids[kind].intersection(row[kind] for row in rows)
        if overlap:
            raise ValueError(f'Frozen final overlaps development by {kind}: {len(overlap)}')
    return {'frozen_images': len(frozen), 'frozen_groups': len({r['group'] for r in frozen}),
            'development_images': len(rows), 'overlap_path_sha_group': 0}


def initialize(recipe, labels):
    bundle = Path(recipe['initial_bundle'])
    meta = json.loads((bundle / 'metadata.json').read_text(encoding='utf-8'))
    old_labels = meta['labels']
    if labels[:len(old_labels)] != old_labels:
        raise ValueError('The original label order must be preserved')
    model = build_model(recipe['architecture'], len(old_labels), False, input_size=recipe['input_size'])
    state = torch.load(bundle / 'weights.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(state, strict=True)
    if recipe['architecture'] == 'dinov2_vitb14_reg4':
        old = model.head
    else:
        old = model.classifier[-1]
    new = nn.Linear(old.in_features, len(labels))
    with torch.no_grad():
        new.weight[:len(old_labels)].copy_(old.weight)
        new.bias[:len(old_labels)].copy_(old.bias)
        # Match scale of the learned crop head, rather than timm/torch defaults.
        nn.init.normal_(new.weight[len(old_labels):], std=float(old.weight.std()))
        new.bias[len(old_labels):].fill_(float(old.bias.mean()))
    if not torch.equal(new.weight[:len(old_labels)], old.weight):
        raise AssertionError('Old classifier rows changed during expansion')
    if recipe['architecture'] == 'dinov2_vitb14_reg4':
        model.head = new
    else:
        model.classifier[-1] = new
    return model, meta


def scored(truth, predicted, labels):
    matrix = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for target, pred in zip(truth, predicted):
        matrix[int(target), int(pred)] += 1
    result = metrics(matrix)
    present = np.asarray(result['counts']) > 0
    result['present_class_macro_f1'] = float(np.asarray(result['f1'])[present].mean()) if present.any() else None
    result['present_labels'] = [label for label, valid in zip(labels, present) if valid]
    return result


@torch.inference_mode()
def predict(model, data_root, rows, labels, size, batch_size, device='cuda'):
    loader = DataLoader(Images(data_root, rows, labels, size, resize='letterbox'), batch_size=batch_size,
                        shuffle=False, num_workers=0, pin_memory=device == 'cuda')
    model.eval()
    truth, logits = [], []
    for images, target in loader:
        # FP32 evaluation matches the Predictor serving path.
        logits.append(model(images.to(device)).float().cpu())
        truth.extend(target.tolist())
    return np.asarray(truth), torch.cat(logits).numpy()


def validation_report(truth, logits, labels):
    predicted = logits.argmax(1)
    result = scored(truth, predicted, labels)
    old = truth < 14
    result['old14'] = scored(truth[old], predicted[old], labels)
    result['new2'] = scored(truth[~old], predicted[~old], labels)
    return result


def training(args):
    torch.set_num_threads(4)
    torch.manual_seed(COMMON['seed']); np.random.seed(COMMON['seed']); random.seed(COMMON['seed'])
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This predeclared recipe requires BF16 CUDA; do not silently substitute')
    recipe = RECIPES[args.candidate]
    output = BASE / args.candidate
    if (output / 'training-complete.json').exists():
        raise RuntimeError('This candidate is already complete; do not overwrite its identity')
    config = json.loads(args.labels.read_text(encoding='utf-8'))
    labels = list(config['labels'])
    if len(labels) != 16 or labels[-2:] != ['carrot', 'radish']:
        raise ValueError('This recipe is specifically the fixed 14+2 expansion')
    rows = enrich(read_manifest(args.manifest), args.sources)
    frozen = csv_rows(args.frozen)
    isolation = assert_isolated(rows, frozen)
    if len(frozen) != 779:
        raise ValueError('The original 779 final identities must remain intact')
    active_hash = digest(ACTIVE / 'weights.pt')
    identity = {
        'candidate': args.candidate, **recipe, **COMMON,
        'manifest_sha256': digest(args.manifest), 'labels_sha256': digest(args.labels),
        'sources_sha256': digest(args.sources), 'frozen_sha256': digest(args.frozen),
        'initial_weights_sha256': digest(Path(recipe['initial_bundle']) / 'weights.pt'),
        'teacher_weights_sha256': active_hash, 'runner_sha256': digest(__file__),
        'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
    }
    plan = output / 'execution-recipe.json'
    if plan.exists() and json.loads(plan.read_text(encoding='utf-8')) != identity:
        raise RuntimeError('Candidate identity changed after it was frozen')
    dump(plan, identity); dump(output / 'isolation.json', isolation)
    root = args.data_root.resolve()
    for row in rows + frozen:
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root) or digest(path) != row['sha256']:
            raise ValueError('Image identity mismatch: ' + row['path'])
    train_rows = [row for row in rows if row['split'] == 'train']
    val_rows = [row for row in rows if row['split'] == 'val']
    if any(set(r['label'] for r in selected) != set(labels) for selected in (train_rows, val_rows)):
        raise ValueError('Training and validation must cover all 16 classes')
    dataset = Images(root, train_rows, labels, recipe['input_size'], True, resize='letterbox', augmentation='light')
    dataset.verify_each_read = False
    weights = sampling_weights(train_rows)
    generator = torch.Generator().manual_seed(COMMON['seed'])
    sampler = WeightedRandomSampler(weights, len(train_rows), replacement=True, generator=generator)
    loader = DataLoader(dataset, batch_size=recipe['batch_size'], sampler=sampler, num_workers=0, pin_memory=True)
    model, initial_meta = initialize(recipe, labels)
    model = model.cuda()
    teacher_meta = json.loads((ACTIVE / 'metadata.json').read_text(encoding='utf-8'))
    teacher = build_model(teacher_meta['architecture'], 14, False, input_size=teacher_meta['input_size'])
    teacher.load_state_dict(torch.load(ACTIVE / 'weights.pt', map_location='cpu', weights_only=True))
    teacher = teacher.cuda().eval().requires_grad_(False)
    head_ids = {id(p) for p in classification_head(model, recipe['architecture']).parameters()}
    optimizer = torch.optim.AdamW([
        {'params': [p for p in model.parameters() if id(p) not in head_ids], 'name': 'backbone'},
        {'params': [p for p in model.parameters() if id(p) in head_ids], 'name': 'head'},
    ], lr=recipe['backbone_lr'], weight_decay=COMMON['weight_decay'])
    best, stale, history = -1., 0, []
    metadata = {
        'schema_version': 1, 'task': 'crop_identification', 'architecture': recipe['architecture'],
        'labels': labels, 'label_names': config['labels'], 'input_size': recipe['input_size'],
        'normalization': 'imagenet', 'resize': 'letterbox', 'augmentation': 'light',
        'version': 'crop-round2-' + args.candidate, 'threshold': .98, 'margin': .25,
        'temperature': 1., 'validated': False, 'development_only': True, 'field_verified': False,
        'release_stage': 'development', 'method': 'validation_informed_full_backbone_finetune_with_padded16_distillation',
        'manifest_sha256': identity['manifest_sha256'], 'training_config': identity,
        'train_counts': dict(Counter(r['label'] for r in train_rows)),
        'limitations': 'Development sources include previously evaluated root/leaf images. Their fit is not unseen-source accuracy. Frozen 779 is reporting-only, not a fresh new final. No domestic field validation.',
    }
    dump(output / 'sampling.json', {
        'description': COMMON['sampler'], 'number_of_draws_per_epoch': len(train_rows),
        'expected_class_probability': {label: float(weights[[r['label'] == label for r in train_rows]].sum() / weights.sum()) for label in labels},
        'raw_class_counts': dict(Counter(r['label'] for r in train_rows)),
    })
    bundle = output / 'bundle'; bundle.mkdir(exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    for epoch in range(recipe['epochs']):
        epoch_start = time.perf_counter()
        backbone_active = epoch >= COMMON['head_warmup_epochs']
        model.requires_grad_(backbone_active)
        model.train(backbone_active)
        classification_head(model, recipe['architecture']).train().requires_grad_(True)
        progress = max(0, epoch - COMMON['head_warmup_epochs']) / max(1, recipe['epochs'] - COMMON['head_warmup_epochs'] - 1)
        scale = .1 + .9 * .5 * (1 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group['lr'] = (recipe['backbone_lr'] * scale if group['name'] == 'backbone' else
                           recipe['backbone_lr'] * COMMON['head_multiplier_after_warmup'] * scale if backbone_active else COMMON['head_warmup_lr'])
        ce_total = kd_total = correct = samples = steps = 0
        for images, target in loader:
            images, target = images.cuda(non_blocking=True), target.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(images)
                ce = F.cross_entropy(logits, target, label_smoothing=COMMON['label_smoothing'])
                old = target < 14
                kd = logits.new_zeros(())
                if old.any():
                    with torch.no_grad():
                        teacher_images = images[old]
                        if recipe['input_size'] != teacher_meta['input_size']:
                            teacher_images = F.interpolate(teacher_images, (teacher_meta['input_size'], teacher_meta['input_size']), mode='bilinear', align_corners=False)
                        reference = teacher(teacher_images)
                    temperature = COMMON['distillation_temperature']
                    target_probabilities = F.pad(F.softmax(reference.float() / temperature, dim=1), (0, len(labels) - 14))
                    kd = F.kl_div(F.log_softmax(logits[old].float() / temperature, dim=1),
                                  target_probabilities, reduction='batchmean') * temperature ** 2
                loss = ce + COMMON['distillation_weight'] * kd
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; abort without changing recipe')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            count = len(target)
            ce_total += float(ce.detach()) * count; kd_total += float(kd.detach()) * count
            correct += int((logits.argmax(1) == target).sum()); samples += count; steps += 1
            if steps % 100 == 0:
                print(json.dumps({'candidate': args.candidate, 'epoch': epoch + 1, 'batch': steps, 'batches': len(loader)}), flush=True)
        truth, logits = predict(model, root, val_rows, labels, recipe['input_size'], recipe['batch_size'])
        report = validation_report(truth, logits, labels)
        report.update(epoch=epoch + 1, seconds=round(time.perf_counter() - epoch_start, 3),
                      ce_loss=ce_total / samples, distillation_loss=kd_total / samples,
                      train_accuracy=correct / samples, draws=samples, optimizer_updates=steps,
                      full_backbone=backbone_active,
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      learning_rates={g['name']: g['lr'] for g in optimizer.param_groups})
        history.append(report)
        if backbone_active and report['macro_f1'] > best:
            best, stale = report['macro_f1'], 0
            torch.save(model.state_dict(), bundle / 'weights.pt')
            metadata['validation'] = report
            dump(bundle / 'metadata.json', metadata)
        elif backbone_active:
            stale += 1
        dump(output / 'training.json', history)
        print(json.dumps({'candidate': args.candidate, 'epoch': epoch + 1, 'full_backbone': backbone_active,
                          'seconds': report['seconds'], 'val_macro_f1': report['macro_f1'],
                          'old14_accuracy': report['old14']['accuracy'], 'new2_accuracy': report['new2']['accuracy'],
                          'train_accuracy': report['train_accuracy'], 'best_eligible_val_macro_f1': best}), flush=True)
        if stale >= COMMON['patience']:
            break
    del model, teacher, optimizer
    gc.collect(); torch.cuda.empty_cache()
    # Proof that the selected checkpoint really updated the backbone.
    final = torch.load(bundle / 'weights.pt', map_location='cpu', weights_only=True)
    initial = torch.load(Path(recipe['initial_bundle']) / 'weights.pt', map_location='cpu', weights_only=True)
    excluded = 'head.' if recipe['architecture'] == 'dinov2_vitb14_reg4' else 'classifier.'
    deltas = []
    for name, value in initial.items():
        if not name.startswith(excluded) and value.is_floating_point() and not torch.equal(value, final[name]):
            deltas.append({'tensor': name, 'max_absolute_change': float((value - final[name]).abs().max())})
    if not deltas:
        raise RuntimeError('Selected candidate did not change backbone weights')
    dump(output / 'backbone-update-proof.json', {'changed_tensors': len(deltas), 'tensor_deltas': deltas})
    if active_hash != digest(ACTIVE / 'weights.pt'):
        raise RuntimeError('Active weights changed during the isolated experiment')
    dump(output / 'training-complete.json', {'seconds': time.perf_counter() - begin,
         'epochs_completed': len(history), 'best_epoch': metadata['validation']['epoch'],
         'best_val_macro_f1': best, 'peak_gpu_MiB': torch.cuda.max_memory_allocated() / 1024**2,
         'weights_sha256': digest(bundle / 'weights.pt'), 'active_weights_unchanged': True,
         'changed_backbone_tensors': len(deltas), 'final_779_evaluated': False})


def split_reports(model, root, selected, labels, recipe, output, name, scope):
    if not selected:
        return None
    signature = {'rows_sha256': hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest(),
                 'weights_sha256': digest(output / 'bundle/weights.pt'), 'input_size': recipe['input_size']}
    report_path = output / f'evaluation-{name}.json'
    if report_path.exists():
        cached = json.loads(report_path.read_text(encoding='utf-8'))
        if cached.get('identity') != signature:
            raise RuntimeError('Existing reporting result identity differs; do not silently overwrite')
        return cached
    truth, logits = predict(model, root, selected, labels, recipe['input_size'], recipe['batch_size'])
    predicted = logits.argmax(1)
    report = validation_report(truth, logits, labels)
    report['identity'] = signature
    report['scope'] = scope
    report['breakdowns'] = {}
    for field in ('domain', 'root_variant', 'source', 'evidence_status'):
        values = sorted({r.get(field, 'unspecified') or 'unspecified' for r in selected})
        report['breakdowns'][field] = {}
        for value in values:
            mask = np.asarray([(r.get(field, 'unspecified') or 'unspecified') == value for r in selected])
            report['breakdowns'][field][value] = scored(truth[mask], predicted[mask], labels)
    output.mkdir(parents=True, exist_ok=True)
    with (output / f'predictions-{name}.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        columns = ['path', 'true', 'predicted', 'correct', 'domain', 'root_variant', 'source', 'evidence_status']
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
        for row, target, pred in zip(selected, truth, predicted):
            writer.writerow({**{k: row.get(k, '') for k in columns if k not in ('true','predicted','correct')},
                             'true': labels[target], 'predicted': labels[pred], 'correct': int(target == pred)})
    dump(output / f'evaluation-{name}.json', report)
    save_confusion(report['confusion_matrix'], labels, output / f'confusion-{name}.png')
    return report


def report_all(args):
    # Refuse evaluation until every recipe is fixed and training has finished.
    for candidate in RECIPES:
        if not (BASE / candidate / 'training-complete.json').exists():
            raise RuntimeError('Both candidates must finish before report-only final evaluation')
    if (BASE / 'comparison.json').exists():
        raise RuntimeError('Final report already produced; do not rerun a final selection loop')
    rows = enrich(read_manifest(args.manifest), args.sources)
    frozen = csv_rows(args.frozen)
    labels = list(json.loads(args.labels.read_text(encoding='utf-8'))['labels'])
    selected_by_val = max(RECIPES, key=lambda c: json.loads((BASE / c / 'training-complete.json').read_text(encoding='utf-8'))['best_val_macro_f1'])
    dump(BASE / 'selection-before-final.json', {'selected_by_development_val_only': selected_by_val,
         'candidate_sha256': {c: digest(BASE / c / 'bundle/weights.pt') for c in RECIPES},
         'note': 'Frozen779 and challenge predictions do not choose the architecture or an epoch'})
    active_hash = digest(ACTIVE / 'weights.pt')
    summary = {'selected_by_development_val_only': selected_by_val, 'active_model_replaced': False, 'field_verified': False,
               'baseline_779': json.loads((ACTIVE / 'evaluation-holdout.json').read_text(encoding='utf-8')), 'candidates': {}}
    torch.set_num_threads(4)
    for candidate, recipe in RECIPES.items():
        output = BASE / candidate
        model = build_model(recipe['architecture'], len(labels), False, input_size=recipe['input_size'])
        model.load_state_dict(torch.load(output / 'bundle/weights.pt', map_location='cpu', weights_only=True))
        model = model.cuda().eval()
        reports = {}
        for name, selected, scope in [
            ('development-validation', [r for r in rows if r['split'] == 'val'], 'used for model/epoch selection; not independent final'),
            ('development-test', [r for r in rows if r['split'] == 'test'], 'already-seen development holdout; report only'),
            ('seen-source-train-fit', [r for r in rows if r['split'] == 'train' and r['label'] in labels[-2:]], 'resubstitution on training images; cannot estimate new-source accuracy'),
            ('frozen-779', frozen, 'original old14 final identities; previously observed benchmark; regression reporting only, never re-tuned'),
        ]:
            reports[name] = split_reports(model, args.data_root, selected, labels, recipe, output, name, scope)
        if args.challenge:
            challenge = enrich(csv_rows(args.challenge), args.challenge_sources)
            assert_isolated(rows + frozen, challenge)
            reports['new-source-challenge'] = split_reports(model, args.data_root, challenge, labels, recipe, output,
                'new-source-challenge', 'whole unseen source held out before training; no architecture or hyperparameter selection')
        summary['candidates'][candidate] = {name: {key: report.get(key) for key in ('accuracy', 'macro_f1', 'present_class_macro_f1', 'old14', 'new2', 'breakdowns', 'scope')} for name, report in reports.items() if report}
        del model; gc.collect(); torch.cuda.empty_cache()
    summary['active_weights_unchanged'] = active_hash == digest(ACTIVE / 'weights.pt')
    summary['limitations'] = 'No new domestic paired root/whole-plant/leaf field final. A small iNat validation cannot establish broad crop coverage. Training-source fit is not generalization. No production promotion is performed.'
    dump(BASE / 'comparison.json', summary)
    print(json.dumps({'selected_by_val': selected_by_val, 'active_weights_unchanged': summary['active_weights_unchanged'],
          'frozen779_accuracy': {c: d['frozen-779']['accuracy'] for c,d in summary['candidates'].items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['train', 'report'])
    parser.add_argument('--candidate', choices=RECIPES)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--sources', type=Path, required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--challenge', type=Path)
    parser.add_argument('--challenge-sources', type=Path)
    args = parser.parse_args()
    if args.action == 'train':
        if args.candidate is None:
            parser.error('--candidate is required for train')
        training(args)
    else:
        report_all(args)


if __name__ == '__main__':
    main()

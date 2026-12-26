"""冻结 ImageNet 骨干的线性分类基线：用 CPU/GPU 缓存特征，再比较分类头。

这是与全量微调不同的便宜对照，并不冒充端到端训练。增强只对训练图进行；
验证和测试只用固定变换。输出沿用 Predictor 的模型包，方便与完整微调比较。
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import random
import time
import warnings

import numpy as np
import PIL
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import DINOV2_VITB14_REG4
from .training_support import require_training_support, require_index_support
from .model import build_model
from .sampling import sampling_plan
from .train import Images, metrics, read_manifest, _task_metadata
from .experiment_report import save_confusion


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def backend_precision():
    return {'matmul_allow_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
            'cudnn_allow_tf32': bool(torch.backends.cudnn.allow_tf32),
            'float32_matmul_precision': torch.get_float32_matmul_precision()}


def replace_head(model, architecture, head):
    """只换最后的线性层；ConvNeXt 自带的归一化层仍参与特征提取。"""
    if architecture in {'swin_t', DINOV2_VITB14_REG4}:
        previous, model.head = model.head, head
    else:
        previous, model.classifier[-1] = model.classifier[-1], head
    return previous


def linear_weights(classifier):
    """把 sklearn 的线性判别式搬到 PyTorch，不改变类别顺序或预测分数。

    二分类 sklearn 用一个 sigmoid 分数；对称的两个 logits 经过 softmax 等价。
    多类别直接使用每类一行的权重。导出后仍由原 Predictor 做统一图像变换。
    """
    weights = classifier.coef_
    bias = classifier.intercept_
    if len(classifier.classes_) == 2:
        weights = np.concatenate([-weights / 2, weights / 2])
        bias = np.concatenate([-bias / 2, bias / 2])
    return weights.astype('float32'), bias.astype('float32')


def install_head(model, architecture, classifier, classes):
    if not np.array_equal(classifier.classes_, np.arange(classes)):
        raise ValueError('分类头缺少类别，不能导出不对应标签顺序的权重')
    weights, bias = linear_weights(classifier)
    head = nn.Linear(weights.shape[1], classes)
    with torch.no_grad():
        head.weight.copy_(torch.from_numpy(weights))
        head.bias.copy_(torch.from_numpy(bias))
    replace_head(model, architecture, head)
    return model.eval()


def prediction_metrics(truth, predicted, classes):
    matrix = np.zeros((classes, classes), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    return metrics(matrix)


@torch.inference_mode()
def encode(model, root, rows, labels, size, *, training=False, augmentation='light', batch_size=16, device='cpu',
           deadline=None, cuda_limits=None, dataset_factory=None):
    """复用训练模块的图像变换和 SHA 校验；只存特征张量，不存增强图片副本。"""
    factory = Images if dataset_factory is None else dataset_factory
    dataset = factory(root, rows, labels, size, training, resize='letterbox', augmentation=augmentation)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    vectors, targets = [], []
    for images, truth in tqdm(loader, desc='增强特征' if training else '固定特征', unit='batch'):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('Feature extraction deadline exceeded')
        # ViT 的 CLS 输出可能只是全体 patch token 的视图。独立复制小型特征，
        # 让这一批的大型 token 存储立即释放，不随 vectors 累积到整个数据集结束。
        # 只把当前批送到指定设备；特征立即拷回 CPU，避免整套数据占满显存。
        vectors.append(model(images.to(device)).cpu().numpy().copy())
        if not np.isfinite(vectors[-1]).all():
            raise ValueError('Nonfinite encoded features')
        if cuda_limits is not None and str(device).startswith('cuda'):
            allocated, reserved, free = cuda_limits
            if (torch.cuda.max_memory_allocated() > allocated or torch.cuda.max_memory_reserved() > reserved
                    or torch.cuda.mem_get_info()[0] < free):
                raise RuntimeError('Feature extraction CUDA memory limit exceeded')
        targets.append(truth.numpy())
    return np.concatenate(vectors), np.concatenate(targets)


@torch.inference_mode()
def encode_parent_bundle(bundle, root, rows, target_labels, *, batch_size=8, device='cpu',
                         allowed_splits=('train', 'val'), deadline=None, cuda_limits=None, gpu_lock=None):
    """Raw final-affine inputs from an exact adapted parent, for crop expansion.

    Parent logits/weights retain the parent's class coordinates. Targets refer to
    the separate expanded label list. No post-hook L2/standard normalization is
    applied, so frozen prefix rows and an existing organ head keep their axes.
    This opt-in helper does not change the public-initialization probe defaults.
    """
    from .gpu_queue import gpu_lease
    from .inference import Predictor
    from .model import classification_head
    from .preprocessing.image_sources import ImageSourceReader

    root, bundle = Path(root).resolve(), Path(bundle).resolve()
    if (not bundle.is_relative_to(root) or not rows or type(batch_size) is not int or batch_size < 1
            or not target_labels or len(set(target_labels)) != len(target_labels)
            or not allowed_splits or set(allowed_splits) - {'train', 'val', 'test'}):
        raise ValueError('Explicit bounded parent, rows, target labels and allowed splits are required')
    metadata_path, weights_path = bundle / 'metadata.json', bundle / 'weights.pt'
    metadata = json.loads(metadata_path.read_text(encoding='utf-8-sig'))
    parent_labels = metadata['labels']
    if not parent_labels or list(target_labels[:len(parent_labels)]) != parent_labels:
        raise ValueError('Expanded target labels must retain the complete parent prefix order')
    if any(row.get('label') not in target_labels or row.get('split') not in allowed_splits for row in rows):
        raise ValueError('Manifest contains an undeclared target or sealed evaluation role')
    if len({row.get('sha256') for row in rows}) != len(rows):
        raise ValueError('A raw parent image may only have one declared expansion view')
    with weights_path.open('rb') as stream:
        weights_sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    if metadata.get('weights_sha256') != weights_sha:
        raise ValueError('Parent checkpoint differs from its declared metadata identity')
    lock_path = Path(gpu_lock) if gpu_lock is not None else Path(__file__).resolve().parents[2] / '.cache/gpu-queue.lock'
    lease = gpu_lease(lock_path, 'parent-final-affine-features', timeout=1) if str(device).startswith('cuda') else nullcontext()
    old_precision = backend_precision()
    with lease:
        predictor = head = layers = captured = value = expected = None
        try:
            torch.set_float32_matmul_precision('highest')
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            predictor = Predictor(bundle, device=device)
            predictor.model.requires_grad_(False).eval()
            head = classification_head(predictor.model, metadata['architecture'])
            layers = [layer for layer in head.modules() if isinstance(layer, nn.Linear)]
            if not layers:
                raise ValueError('Parent has no final affine classifier')
            head = layers[-1]
            layer_name = next(name for name, module in predictor.model.named_modules() if module is head)
            if head.out_features != len(parent_labels):
                raise ValueError('Parent final affine rows do not match parent labels')
            tensor_digest = backbone_digest(predictor.model)
            parent_weight = head.weight.detach().float().cpu().numpy().copy()
            parent_bias = (head.bias.detach().float().cpu().numpy().copy() if head.bias is not None
                           else np.zeros(len(parent_labels), dtype=np.float32))
            vectors, logits = [], []
            with ImageSourceReader(root) as reader:
                for start in range(0, len(rows), batch_size):
                    if deadline is not None and time.monotonic() >= deadline:
                        raise TimeoutError('Parent feature extraction deadline exceeded')
                    batch = []
                    for row in rows[start:start + batch_size]:
                        with reader.image(row) as image:
                            batch.append(predictor.transform(image))
                    captured = []
                    handle = head.register_forward_pre_hook(lambda _module, args: captured.append(args[0].detach()))
                    try:
                        value = predictor.model(torch.stack(batch).to(predictor.device))
                    finally:
                        handle.remove()
                    if len(captured) != 1 or captured[0].shape != (len(batch), head.in_features):
                        raise ValueError('Parent final-affine input was not captured once per batch')
                    expected = torch.nn.functional.linear(captured[0], head.weight, head.bias)
                    if (not torch.isfinite(value).all()
                            or not torch.allclose(value, expected, rtol=1e-4, atol=1e-5)):
                        raise ValueError('Parent features are not the actual raw-logit affine inputs')
                    vectors.append(captured[0].float().cpu().numpy().copy())
                    logits.append(value.float().cpu().numpy().copy())
                    if cuda_limits is not None and str(device).startswith('cuda'):
                        allocated, reserved, free = cuda_limits
                        if (torch.cuda.max_memory_allocated() > allocated or torch.cuda.max_memory_reserved() > reserved
                                or torch.cuda.mem_get_info()[0] < free):
                            raise RuntimeError('Parent feature extraction CUDA memory limit exceeded')
            if backbone_digest(predictor.model) != tensor_digest:
                raise ValueError('A parent encoder, crop-head or organ tensor changed')
            x, z = np.concatenate(vectors), np.concatenate(logits)
            if not np.isfinite(x).all() or not np.allclose(x @ parent_weight.T + parent_bias, z, rtol=1e-4, atol=1e-4):
                raise ValueError('Exported raw feature axes do not reproduce parent logits')
            return {'x': x, 'y': np.array([target_labels.index(row['label']) for row in rows], dtype=np.int64),
                    'parent_logits': z, 'parent_weight': parent_weight, 'parent_bias': parent_bias,
                    'row_identity': [tuple(row.get(key, '') for key in
                                          ('path', 'label', 'group', 'sha256', 'split', 'archive', 'member', 'crop_box')) for row in rows],
                    'identity': {'parent_weights_sha256': weights_sha, 'parent_metadata_sha256': digest(metadata_path),
                        'parent_labels': list(parent_labels), 'target_labels': list(target_labels),
                        'parent_logit_labels': list(parent_labels), 'feature_layer': layer_name,
                        'feature_dimension': head.in_features, 'feature_normalization': 'raw_final_affine_input',
                        'input_size': metadata['input_size'], 'resize': metadata.get('resize', 'stretch'),
                        'allowed_splits': list(allowed_splits), 'parent_all_tensor_digest_before_after': tensor_digest,
                        'parent_tensors_unchanged': True, 'organ_flags_promoted': False}}
        finally:
            if str(device).startswith('cuda'):
                # Release tensors before the shared lease, including a failed
                # forward, so another worker cannot inherit occupied VRAM.
                predictor = head = layers = captured = value = expected = None
                gc.collect()
                if torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            torch.set_float32_matmul_precision(old_precision['float32_matmul_precision'])
            torch.backends.cuda.matmul.allow_tf32 = old_precision['matmul_allow_tf32']
            torch.backends.cudnn.allow_tf32 = old_precision['cudnn_allow_tf32']


def validate_source_images(root, rows):
    """即使命中特征缓存也校验原图，避免缓存掩盖后来改图或错误目录。"""
    root = root.resolve()
    for row in tqdm(rows, desc='核对特征来源', unit='image', leave=False):
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root) or digest(path) != row['sha256']:
            raise ValueError('图片路径或内容与清单不一致，不能复用特征缓存')


def backbone_digest(model):
    """摘要覆盖实际冻结权重及缓冲区，不能只靠架构名推测预训练版本。"""
    result = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        result.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        result.update(tensor.numpy().tobytes())
    return result.hexdigest()


def feature_cache(args, model, rows, labels):
    """缓存与数据、骨干、变换和随机种子绑定。改配置后必须明确换实验目录。

    原图训练特征一遍，额外增强 views 遍；每一遍都读取全部训练照片。验证/测试
    不生成随机视图。固定骨干不使用任何本项目标签训练，预提取测试特征不拟合参数。
    """
    splits = ('train', 'val') if getattr(args, 'development_only', False) else ('train', 'val', 'test')
    rows = [row for row in rows if row['split'] in splits]
    validate_source_images(args.data_root, rows)
    # Images 定义在 train.py；Pillow/torchvision 也会影响解码和图像变换。
    files = [Path(__file__), *(Path(__file__).with_name(name) for name in
                              ('model.py', 'augmentation.py', 'train.py', 'training_support.py'))]
    identity = dict(manifest=digest(args.manifest), labels=digest(args.labels), architecture=args.architecture,
                    input_size=args.input_size, views=args.views, augmentation=args.augmentation,
                    seed=args.seed, device=getattr(args, 'device', 'cpu'), torch=torch.__version__, torchvision=torchvision.__version__,
                    pillow=PIL.__version__, numpy=np.__version__, backbone_sha256=backbone_digest(model),
                    evaluation_splits=list(splits), backend_precision=backend_precision(),
                    code={p.name: digest(p) for p in files})
    cache = args.output / 'features.npz'
    sidecar = args.output / 'features.json'
    if cache.exists() and sidecar.exists():
        saved = json.loads(sidecar.read_text(encoding='utf-8'))
        checksum = saved.pop('cache_sha256', None)
        if saved != identity:
            raise ValueError('特征缓存与当前实验配置或冻结骨干不同，请核对实验目录；不修改数据目录')
        if checksum != digest(cache):
            raise ValueError('特征缓存内容校验失败，不能继续导出模型')
        print('复用已完成特征缓存：', cache, flush=True)
        with np.load(cache) as data:
            return {name: data[name] for name in data.files}
    values = {}
    for split in splits:
        selected = [row for row in rows if row['split'] == split]
        if not selected:
            raise ValueError(f'{split} 划分没有照片')
        runtime = {'deadline': getattr(args, 'deadline', None), 'cuda_limits': getattr(args, 'cuda_limits', None)}
        vectors, target = encode(model, args.data_root, selected, labels, args.input_size, batch_size=args.batch_size, device=getattr(args, 'device', 'cpu'), **runtime)
        if split == 'train':
            all_vectors, all_targets = [vectors], [target]
            for view in range(args.views):
                torch.manual_seed(args.seed + view)
                random.seed(args.seed + view)
                np.random.seed(args.seed + view)
                augmented, augmented_target = encode(model, args.data_root, selected, labels, args.input_size,
                    training=True, augmentation=args.augmentation, batch_size=args.batch_size, device=getattr(args, 'device', 'cpu'), **runtime)
                all_vectors.append(augmented)
                all_targets.append(augmented_target)
            vectors, target = np.concatenate(all_vectors), np.concatenate(all_targets)
        values[split + '_x'], values[split + '_y'] = vectors, target
    # 写完后再替换正式文件，断电或中止不会把半个 npz 当成已完成缓存。
    temporary = cache.with_name('.features.pending.npz')
    temporary_sidecar = sidecar.with_suffix('.json.tmp')
    try:
        np.savez_compressed(temporary, **values)
        write_json(temporary_sidecar, {**identity, 'cache_sha256': digest(temporary)})
        temporary.replace(cache)
        temporary_sidecar.replace(sidecar)
    finally:
        temporary.unlink(missing_ok=True)
        temporary_sidecar.unlink(missing_ok=True)
    return values


def fitting_weights(args, rows, labels):
    """Keep class/group mass fixed across views; never use validation labels."""
    if getattr(args, 'sample_weighting', 'class') == 'class':
        return None, 'balanced', {'mode': 'class', 'implementation': 'sklearn class_weight'}
    train = [row for row in rows if row['split'] == 'train']
    weights, plan = sampling_plan(train, labels, 'class-group', class_weight_power=0.)
    weights = np.asarray(weights, dtype=np.float64)
    weights *= len(train) / weights.sum()
    weights = np.tile(weights / (1 + args.views), 1 + args.views)
    return weights, None, {**plan, 'implementation': 'sample weights, no resampling',
                           'total_fit_mass': float(weights.sum()), 'views_per_original': 1 + args.views}


def run(args):
    config = json.loads(args.labels.read_text(encoding='utf-8-sig'))
    task_metadata = _task_metadata(config)
    labels = list(config['labels'])
    rows = read_manifest(args.manifest)
    require_training_support(rows, labels, context="linear probe after manifest filtering")
    if set(row['label'] for row in rows) != set(labels):
        raise ValueError('数据类别与标签表不一致')
    splits = ('train', 'val') if getattr(args, 'development_only', False) else ('train', 'val', 'test')
    rows = [row for row in rows if row['split'] in splits]
    for split in splits:
        if {row['label'] for row in rows if row['split'] == split} != set(labels):
            raise ValueError(f'{split} 没有覆盖全部类别')
    require_training_support(rows, labels, context="linear probe final train rows")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    model = build_model(args.architecture, len(labels), pretrained=True, input_size=args.input_size,
                        pretrained_weights=getattr(args, 'pretrained_weights', None)).eval().requires_grad_(False)
    model.to(getattr(args, 'device', 'cpu'))
    replace_head(model, args.architecture, nn.Identity())
    frozen_before = backbone_digest(model)
    data = feature_cache(args, model, rows, labels)
    if backbone_digest(model) != frozen_before:
        raise RuntimeError('Frozen backbone changed during feature extraction')
    if not all(np.isfinite(value).all() for value in data.values()):
        raise ValueError('Nonfinite cached features')
    sample_weight, class_weight, weight_plan = fitting_weights(args, rows, labels)
    require_index_support(data["train_y"], len(labels), context="linear probe cached targets")
    candidates, best, best_score = [], None, -1.0
    # C 是正则强度的倒数；仅验证集选择它，测试集完全不参与选参数。
    for strength in args.c_values:
        if getattr(args, 'deadline', None) is not None and time.monotonic() >= args.deadline:
            raise TimeoutError('Classifier fitting deadline exceeded')
        classifier = LogisticRegression(C=strength, class_weight=class_weight, max_iter=2000, tol=1e-4,
                                        random_state=args.seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            classifier.fit(data['train_x'], data['train_y'], sample_weight=sample_weight)
        converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
        validation = prediction_metrics(data['val_y'], classifier.predict(data['val_x']), len(labels))
        result = dict(C=strength, converged=converged, iterations=classifier.n_iter_.tolist(), validation=validation)
        candidates.append(result)
        write_json(args.output / 'probe-search.json', candidates)
        if (not np.isfinite(classifier.coef_).all() or not np.isfinite(classifier.intercept_).all()
                or (not converged and getattr(args, 'require_all_converged', False))):
            raise RuntimeError('Classifier nonfinite or required convergence failed')
        print(json.dumps({'C': strength, 'converged': converged, 'val_macro_f1': validation['macro_f1']}), flush=True)
        if converged and validation['macro_f1'] > best_score:
            best, best_score = classifier, validation['macro_f1']
    if best is None:
        raise RuntimeError('分类头未收敛，请检查特征或增加迭代次数；不发布半成品')
    model = install_head(model.cpu(), args.architecture, best, len(labels))
    bundle = args.output / 'bundle'
    bundle.mkdir(exist_ok=True)
    torch.save(model.state_dict(), bundle / 'weights.pt')
    validation = prediction_metrics(data['val_y'], best.predict(data['val_x']), len(labels))
    testing = prediction_metrics(data['test_y'], best.predict(data['test_x']), len(labels)) if 'test' in splits else None
    write_json(args.output / 'probe-result.json', {'method': 'frozen_pretrained_linear_probe',
        'selected_C': best.C, 'validation': validation, 'test': testing,
        'training_views_per_photo': 1 + args.views,
        'sample_weighting': weight_plan, 'final_test_evaluated': testing is not None,
        'limitation': '按观察组留出；不是国内田间外测，也没有未知类别拒识验证。'})
    if testing is not None:
        save_confusion(testing['confusion_matrix'], labels, args.output / 'probe-confusion-test.png')
    metadata = dict(schema_version=1, **task_metadata, architecture=args.architecture, labels=labels,
        label_names=config['labels'], input_size=args.input_size, normalization='imagenet', resize='letterbox',
        augmentation=args.augmentation, version=datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S'),
        threshold=getattr(args, 'threshold', .7), margin=getattr(args, 'margin', .12), temperature=1.,
        validated=False, development_only=True, field_verified=False,
        manifest_sha256=digest(args.manifest), seed=args.seed, pretrained=True, device=getattr(args, 'device', 'cpu'), precision='fp32',
        backend_precision=backend_precision(),
        release_stage='development', method='frozen_pretrained_linear_probe', validation=validation,
        feature_cache=json.loads((args.output / 'features.json').read_text(encoding='utf-8')),
        training_config={key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()})
    write_json(bundle / 'metadata.json', metadata)
    print(json.dumps({'bundle': str(bundle), 'validation': validation, 'test': testing}), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--architecture', choices=['swin_t', 'convnext_tiny', DINOV2_VITB14_REG4], default='convnext_tiny')
    parser.add_argument('--pretrained-weights', type=Path, help='Pinned local official DINOv2 initialization')
    parser.add_argument('--development-only', action='store_true', help='Use train/val only; never hash/decode final test images')
    parser.add_argument('--sample-weighting', choices=['class', 'class-group'], default='class')
    parser.add_argument('--threshold', type=float, default=.7)
    parser.add_argument('--margin', type=float, default=.12)
    parser.add_argument('--input-size', type=int, default=224)
    parser.add_argument('--views', type=int, default=2, help='每张训练图额外增强视图数量；不增加独立样本数')
    parser.add_argument('--augmentation', choices=['light', 'field'], default='light')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu',
                        help='冻结骨干提取特征的设备；分类头仍在 CPU 拟合，部署包可在 CPU 加载')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--c-values', nargs='+', type=float, default=[.1, 1., 10.])
    args = parser.parse_args()
    if args.views < 0 or args.threads < 1 or args.batch_size < 1 or any(c <= 0 for c in args.c_values):
        parser.error('视图数不能为负，线程、批量和 C 必须大于 0')
    if not 0 < args.threshold < 1 or not 0 <= args.margin < 1:
        parser.error('Invalid rejection threshold/margin')
    run(args)


if __name__ == '__main__':
    main()

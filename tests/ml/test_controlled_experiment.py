"""配置驱动的受控实验入口：清单准入、新实验目录、执行身份、显存回退和报告。全部用临时目录，不需要显卡。"""
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

from PIL import Image
import pytest
import torch

from ml.agrivision_ml import controlled_experiment as experiments
from ml.agrivision_ml import inference, train as training
from ml.agrivision_ml.frozen_dataset import FREEZE_RECORD, REQUIRED_FILES, file_sha256


REVIEWER = 'controlled-experiment-test-reviewer'
VERSION = 'v20261222-02'
DATASET = f'data/datasets/disease/maize/{VERSION}'
# manifest.jsonl 每行的字段名；path 相对于仓库根目录，组用查重合并后的 group_near。
FIELDS = {'group': 'group_near', 'source': 'source_version', 'split': 'usage'}
# 冻结记录列出的文件：四个必需文件加上清单目录里的其他文件。
LISTED_FILES = (*REQUIRED_FILES, 'rescan.json', 'evaluation-list-map.jsonl', 'fingerprint-gap.jsonl')
CONFIG = 'configs/experiments/maize-c0-clean-baseline.json'


@pytest.fixture(autouse=True)
def accepted_reviewers(monkeypatch):
    # 审核者名单只由 ml/agrivision_ml/review.py 读取；这里配置一个合成的审核者，测试不写任何真实标识。
    monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', REVIEWER)


def approval(config, root):
    """按入口的算法写出一份覆盖本次运行身份的方法审批。"""
    code = {name: file_sha256(root / name) for name in experiments.CODE}
    return {**experiments.approval_identity(config, file_sha256(root / CONFIG), code),
            'dataset_identity': 'd' * 64,
            'content_sha256': {name: file_sha256(root / DATASET / name) for name in LISTED_FILES}}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def stamp(root, dataset):
    """清单内容变了之后，重新写出与之一致的冻结记录和方法审批（测试内部使用）。"""
    config = json.loads((root / CONFIG).read_text(encoding='utf-8'))
    freeze = json.loads((dataset / FREEZE_RECORD).read_text(encoding='utf-8'))
    freeze['files_sha256'] = {name: file_sha256(dataset / name) for name in LISTED_FILES}
    freeze['method_approval']['identity'] = approval(config, root)
    write_json(dataset / FREEZE_RECORD, freeze)


def build_root(tmp_path):
    """一个最小的仓库：历史归档、图片、带冻结记录的清单目录和一份实验配置。"""
    root = tmp_path / 'repo'
    (root / 'artifacts/experiments').mkdir(parents=True)
    # 执行身份要给实际执行的源码计算哈希，所以把模型源码复制进临时仓库。
    shutil.copytree(experiments.ROOT / 'ml/agrivision_ml', root / 'ml/agrivision_ml',
                    ignore=shutil.ignore_patterns('__pycache__'))
    with zipfile.ZipFile(root / 'artifacts/history.zip', 'w'):
        pass
    source = root / 'inputs/source.csv'
    source.parent.mkdir()
    source.write_text('id\n', encoding='utf-8')
    weights = root / 'weights.pth'
    weights.write_bytes(b'initialization')
    (root / 'configs/labels').mkdir(parents=True)
    write_json(root / 'configs/labels/synthetic.json', {'crop': 'maize', 'labels': {'a': 'A', 'b': 'B'}})
    images = root / 'images'
    images.mkdir()
    records = []

    def add(label, group, split, source):
        path = images / f'{len(records)}.png'
        Image.new('RGB', (64, 64), (60 + len(records), 90, 100)).save(path)
        row = {'path': f'images/{path.name}', 'label': label, 'group': group, 'split': split,
               'source': source, 'sha256': file_sha256(path)}
        records.append({FIELDS.get(key, key): value for key, value in row.items()}
                       | {'group_declared': 'declared-' + group, 'collection_group': 'unknown'})

    for index in range(6):
        add('a', f'pv-train-{index}', 'train', 'plantvillage-maize')
    for index in range(4):
        add('a', f'field-train-{index // 2}', 'train', 'pretoria-field')
    for index in range(5):
        add('b', f'pv-b-train-{index}', 'train', 'plantvillage-maize')
    for index in range(3):
        add('a', f'pv-dev-{index}', 'dev', 'plantvillage-maize')
    for index in range(3):
        add('a', f'field-dev-{index}', 'dev', 'pretoria-field')
    for index in range(4):
        add('b', f'pv-b-dev-{index}', 'dev', 'plantvillage-maize')
    records.append({'usage': 'reference', 'path': 'images/never-opened.png'})  # reference 用途的行只核对用途
    config = json.loads((experiments.ROOT / CONFIG).read_text(encoding='utf-8'))
    config.update(label_file='configs/labels/synthetic.json', labels=['a', 'b'], data_root='.')
    config['pretrained'] = {'path': 'weights.pth', 'sha256': file_sha256(weights)}
    config['train'].update(input_size=64, batch_size=2, accumulation_steps=2, device='cpu', epochs=1)
    config['report']['recall_label'] = 'a'
    (root / CONFIG).parent.mkdir(parents=True)
    write_json(root / CONFIG, config)
    dataset = root / DATASET
    dataset.mkdir(parents=True)
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records), encoding='utf-8')
    for name in LISTED_FILES[1:]:
        write_json(dataset / name, {})
    write_json(dataset / 'provenance.json', {
        'training_admission': True, 'identity': 'd' * 64,
        'inputs': [{'role': 'source', 'path': 'inputs/source.csv', 'sha256': file_sha256(source)}]})
    freeze = {'frozen': True, 'version': VERSION, 'training_allowed': True,
              'files_sha256': {name: file_sha256(dataset / name) for name in LISTED_FILES},
              'method_approval': {'decision': 'approved', 'reviewer': REVIEWER, 'conditions_satisfied': True,
                                  'identity': approval(config, root)}}
    write_json(dataset / FREEZE_RECORD, freeze)
    return root, dataset, freeze


def refused(root, output, monkeypatch, match, *, created=False):
    """入口拒绝运行：没有新建实验目录，也没有进入训练。"""
    def unexpected(*_args, **_keywords):
        raise AssertionError('training must not start')

    monkeypatch.setattr(training, 'train', unexpected)
    with pytest.raises((PermissionError, ValueError, OSError), match=match):
        experiments.run(root / CONFIG, output, root=root, execute=True)
    assert output.exists() is created


def test_missing_manifest_is_refused_without_falling_back_to_another_one(tmp_path, monkeypatch):
    root, dataset, _ = build_root(tmp_path)
    # 旁边留一份旧式清单，入口不能改用它。
    (root / 'data/maize/prepared').mkdir(parents=True)
    (root / 'data/maize/prepared/manifest.csv').write_text('path,label,group,sha256,split\n', encoding='utf-8')
    (dataset / 'manifest.jsonl').unlink()
    refused(root, root / 'artifacts/experiments/run-1', monkeypatch, '清单目录缺少 manifest.jsonl')
    shutil.rmtree(dataset)
    refused(root, root / 'artifacts/experiments/run-1', monkeypatch, '清单目录不存在')


@pytest.mark.parametrize('fault, match', [
    ('admission', 'training_admission.*不是 true，清单未允许训练'),
    ('not_frozen', '没有把 frozen 标为 true，清单未冻结'),
    ('no_record', f'缺少 {FREEZE_RECORD}'),
    ('not_allowed', '没有把 training_allowed 标为 true，清单未允许训练'),
    ('content', 'manifest.jsonl 的内容与冻结记录的哈希不一致'),
    ('input', '输入文件与 provenance.json 记录的哈希不一致'),
    ('approval', '方法审批与本次运行的身份不一致'),
    ('no_approval', '没有记录方法审批'),
    ('identity', 'identity 必须是非空字符串'),
    ('version', '记录的版本与配置'),
    ('wrong_type', '不是 true，清单未允许训练'),
    # 现在的清单就是这种状态：冻结记录格式完整，但没有允许训练，也没有方法审批。
    # 拒绝原因必须是训练未获准，而不是格式不匹配。
    ('current_state', '^freeze.json 没有把 training_allowed 标为 true，清单未允许训练$'),
])
def test_unfrozen_or_unadmitted_manifest_is_refused(tmp_path, monkeypatch, fault, match):
    root, dataset, freeze = build_root(tmp_path)
    provenance = json.loads((dataset / 'provenance.json').read_text(encoding='utf-8'))
    if fault == 'admission':
        provenance['training_admission'] = False
    elif fault == 'not_frozen':
        freeze['frozen'] = False
    elif fault == 'no_record':
        (dataset / FREEZE_RECORD).unlink()
    elif fault == 'not_allowed':
        freeze['training_allowed'] = False
    elif fault == 'content':
        with (dataset / 'manifest.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'path': 'images/0.png', 'label': 'a', 'group_near': 'late',
                                      'sha256': '0' * 64, 'source_version': 'plantvillage-maize',
                                      'usage': 'train'}) + '\n')
    elif fault == 'input':
        (root / 'inputs/source.csv').write_text('changed\n', encoding='utf-8')
    elif fault == 'approval':
        freeze['method_approval']['identity']['config_sha256'] = '0' * 64
    elif fault == 'no_approval':
        del freeze['method_approval']
    elif fault == 'identity':
        del provenance['identity']
    elif fault == 'version':
        freeze['version'] = 'v20261221-01'
    elif fault == 'current_state':
        freeze.update(training_allowed=False, method_approval=None)
    else:
        provenance['training_admission'] = 'true'
    write_json(dataset / 'provenance.json', provenance)
    if fault != 'no_record':
        write_json(dataset / FREEZE_RECORD, freeze)
    if fault in ('admission', 'identity', 'wrong_type'):
        # provenance.json 本身在冻结记录的覆盖范围内；改了它之后要重新冻结，才能单独检验准入标记。
        stamp(root, dataset)
    refused(root, root / 'artifacts/experiments/run-1', monkeypatch, match)


@pytest.mark.parametrize('fault, match', [
    ('reviewer', '方法审批与本次运行的身份不一致'), ('source', '方法审批与本次运行的身份不一致'),
    ('review_module', '方法审批与本次运行的身份不一致')])
def test_approval_must_come_from_an_accepted_reviewer_for_this_exact_source(tmp_path, monkeypatch, fault, match):
    root, dataset, freeze = build_root(tmp_path)
    if fault == 'reviewer':
        monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', 'some-other-reviewer')
    else:
        # 审核之后采样模块或共用的审核者名单模块有了一行改动，旧的批准不再覆盖当前的源码。
        changed = 'sampling.py' if fault == 'source' else 'review.py'
        (root / 'ml/agrivision_ml' / changed).write_text('# changed after review\n', encoding='utf-8')
    refused(root, root / 'artifacts/experiments/run-1', monkeypatch, match)


def test_freeze_record_lists_the_files_and_their_hashes(tmp_path, monkeypatch):
    root, dataset, freeze = build_root(tmp_path)
    del freeze['files_sha256']['rescan.json']  # 必需文件之外的文件可以不列出
    del freeze['method_approval']['identity']['content_sha256']['rescan.json']
    write_json(dataset / FREEZE_RECORD, freeze)
    plan = experiments.run(root / CONFIG, root / 'artifacts/experiments/run-0', root=root)
    assert set(plan['identity']['content_sha256']) == set(LISTED_FILES) - {'rescan.json'}
    # (登记的条目, 是否把该文件从磁盘移走, 期望的拒绝原因)；stats.json 这一项只删除登记，不新增条目。
    cases = (('stats.json', False, '必须列出'), ('rescan.json', True, '列出的文件不存在'),
             ('nested/splits.json', False, '条目无效'), (FREEZE_RECORD, False, '条目无效'))
    for name, removed, message in cases:
        altered = json.loads(json.dumps(freeze))
        if name == 'stats.json':
            del altered['files_sha256'][name]
        else:
            altered['files_sha256'][name] = '0' * 64
        write_json(dataset / FREEZE_RECORD, altered)
        if removed:
            (dataset / name).unlink()
        refused(root, root / 'artifacts/experiments/run-1', monkeypatch, message)
    (dataset / 'rescan.json').write_text('{}', encoding='utf-8')
    restored = json.loads(json.dumps(freeze))
    restored['files_sha256']['rescan.json'] = '0' * 64
    write_json(dataset / FREEZE_RECORD, restored)
    refused(root, root / 'artifacts/experiments/run-2', monkeypatch,
            'rescan.json 的内容与冻结记录的哈希不一致')


def test_rows_are_selected_by_usage_and_grouped_by_the_merged_group(tmp_path, monkeypatch):
    root, dataset, _ = build_root(tmp_path)
    # 同一组在 usage 上分开出现在 train 和 dev 时必须拒绝；原来的 split 字段不参与筛选。
    rows = [json.loads(line) for line in (dataset / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    rows[0]['split'], rows[-2]['split'] = 'val', 'train'
    rows[0]['group_declared'] = rows[-2]['group_declared'] = 'shared-declared-group'
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    stamp(root, dataset)
    plan = experiments.run(root / CONFIG, root / 'artifacts/experiments/run-0', root=root)
    assert (plan['train_images'], plan['development_images']) == (15, 10)
    assert plan['identity']['content_sha256']['manifest.jsonl'] == file_sha256(dataset / 'manifest.jsonl')
    rows[-2]['group_near'] = rows[0]['group_near']
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    stamp(root, dataset)
    refused(root, root / 'artifacts/experiments/run-1', monkeypatch, '同时出现在训练和开发划分中')


def test_changed_initialization_weights_are_refused(tmp_path, monkeypatch):
    root, _, _ = build_root(tmp_path)
    (root / 'weights.pth').write_bytes(b'replaced')
    refused(root, root / 'artifacts/experiments/run-1', monkeypatch, '初始化权重的内容与配置记录的哈希不一致')


@pytest.mark.parametrize('archived', [False, True])
def test_used_experiment_directory_is_refused(tmp_path, monkeypatch, archived):
    root, _, _ = build_root(tmp_path)
    output = root / 'artifacts/experiments/used'
    if archived:
        with zipfile.ZipFile(root / 'artifacts/history.zip', 'a') as archive:
            archive.writestr('artifacts/experiments/used/report.json', '{}')
        match = '历史归档中已经用过'
    else:
        output.mkdir()  # 空目录同样算已使用
        match = '实验目录已存在'
    refused(root, output, monkeypatch, match, created=not archived)
    (root / 'artifacts/history.zip').unlink()
    refused(root, root / 'artifacts/experiments/other', monkeypatch, '无法确认实验名没有用过')


def test_plan_prints_sampling_limits_and_starts_nothing(tmp_path, monkeypatch):
    root, dataset, _ = build_root(tmp_path)
    before = {path.name: path.read_bytes() for path in dataset.iterdir()}
    plan = experiments.run(root / CONFIG, root / 'artifacts/experiments/run-1', root=root)
    assert not (root / 'artifacts/experiments/run-1').exists()
    assert before == {path.name: path.read_bytes() for path in dataset.iterdir()}  # 入口不把任何标记置为真
    assert plan['classes'] == 2 and plan['train_images'] == 15 and plan['development_images'] == 10
    assert plan['effective_batch'] == 4 and plan['optimizer_updates_per_epoch'] == 4
    limits = {(cell['label'], cell['source']): cell for cell in plan['max_draws_per_epoch']}
    assert set(limits) == {('a', 'plantvillage-maize'), ('a', 'pretoria-field'), ('b', 'plantvillage-maize')}
    assert limits['a', 'pretoria-field']['max_draws_per_image'] == 2 and limits['a', 'pretoria-field']['effective_groups'] == 2
    assert plan['identity']['config_sha256'] == file_sha256(root / CONFIG)
    assert plan['identity']['inputs']['pretrained']['sha256'] == file_sha256(root / 'weights.pth')
    assert set(plan['identity']['code_sha256']) == set(experiments.CODE)
    assert 'ml/agrivision_ml/review.py' in plan['identity']['code_sha256']
    assert all(name.startswith('ml/agrivision_ml/') for name in plan['identity']['code_sha256'])


def test_accepted_run_trains_reports_and_leaves_the_manifest_untouched(tmp_path, monkeypatch):
    root, dataset, _ = build_root(tmp_path)
    before = {path.name: path.read_bytes() for path in dataset.iterdir()}

    class TinyNetwork(torch.nn.Module):
        def __init__(self, *_args, **_keywords):
            super().__init__()
            self.classifier = torch.nn.Linear(3, 2)

        def forward(self, images):
            return self.classifier(images.mean((2, 3)))

    monkeypatch.setattr(training, 'build_model', TinyNetwork)
    monkeypatch.setattr(inference, 'build_model', TinyNetwork)
    output = root / 'artifacts/experiments/run-1'
    report = experiments.run(root / CONFIG, output, root=root, execute=True)
    assert before == {path.name: path.read_bytes() for path in dataset.iterdir()}
    run = json.loads((output / 'run.json').read_text(encoding='utf-8'))
    assert run['status'] == 'complete' and run['attempts'] == [
        {'attempt': 1, 'bundle': 'attempt-1', 'input_size': 64, 'batch_size': 2, 'accumulation_steps': 2,
         'outcome': 'trained'}]
    assert (output / 'attempt-1/weights.pt').is_file()
    with zipfile.ZipFile(output / 'source.zip') as archive:
        assert sorted(archive.namelist()) == sorted(experiments.CODE)
        # 共用的审核者名单模块在源码快照里，内容与执行身份记录的哈希一致。
        archived = hashlib.sha256(archive.read('ml/agrivision_ml/review.py')).hexdigest()
        assert archived == report['identity']['code_sha256']['ml/agrivision_ml/review.py']
    assert file_sha256(output / 'source.zip') is not None
    metadata = json.loads((output / 'attempt-1/metadata.json').read_text(encoding='utf-8'))
    assert metadata['development_only'] is True and metadata['labels'] == ['a', 'b']
    assert metadata['sampling']['sampler'] == 'capped-exposure' and 'per_source' in metadata['validation']
    # 训练实际抽取的次数等于采样计划给出的类别预算，说明训练路径用的是曝光上限规则的权重。
    epoch = json.loads((output / 'attempt-1/training.json').read_text(encoding='utf-8'))[0]
    assert epoch['train_draws_by_class'] == metadata['sampling']['exposure']['class_budget'] == {'a': 8, 'b': 7}
    assert metadata['training_config']['development_only'] and not (output / 'attempt-2').exists()
    # 分母来自实际清单：开发集 10 张、2 个类别、10 个独立组。
    assert report['development_set']['images'] == 10 and report['development_set']['classes'] == 2
    assert report['development_set']['independent_groups'] == 10
    assert report['development_set']['per_source']['pretoria-field'] == {
        'images': 3, 'macro_f1': pytest.approx(report['development_set']['per_source']['pretoria-field']['macro_f1']),
        'accuracy': report['development_set']['per_source']['pretoria-field']['accuracy']}
    assert report['independent_groups_per_class']['train'] == {'a': 8, 'b': 5}
    assert report['independent_groups_per_class']['dev'] == {'a': 6, 'b': 4}
    assert report['focus_class_recall']['label'] == 'a' and 0 <= report['focus_class_recall']['recall'] <= 1
    assert report['worst_class_recall']['recall'] <= report['focus_class_recall']['recall']
    assert report['plantvillage']['present'] and report['plantvillage']['images'] == 7
    assert report['cpu_latency']['device'] == 'cpu' and report['cpu_latency']['threads'] == 2
    assert 0 < report['cpu_latency']['p50_ms'] <= report['cpu_latency']['p95_ms']
    assert report['selection'] == {'split': 'dev', 'metric': 'macro_f1',
                                   'score': metadata['validation']['macro_f1'], 'best_epoch': 1}
    assert report['training']['optimizer_updates'] == metadata['validation']['optimizer_updates'] == 4
    assert report['identity']['dataset_identity'] == 'd' * 64
    assert json.loads((output / 'report.json').read_text(encoding='utf-8')) == report


def test_out_of_memory_moves_to_a_smaller_microbatch_then_a_lower_resolution(tmp_path, monkeypatch):
    root, _, _ = build_root(tmp_path)
    config = json.loads((root / CONFIG).read_text(encoding='utf-8'))
    config['train'].update(input_size=224, batch_size=4, accumulation_steps=2)
    config['train']['fallbacks'] = [
        {'input_size': 224, 'batch_size': 2, 'accumulation_steps': 4},
        {'input_size': 192, 'batch_size': 4, 'accumulation_steps': 2}]
    write_json(root / CONFIG, config)
    freeze = json.loads((root / DATASET / FREEZE_RECORD).read_text(encoding='utf-8'))
    freeze['method_approval']['identity'] = approval(config, root)
    write_json(root / DATASET / FREEZE_RECORD, freeze)
    seen = []

    def train(args):
        seen.append((args.input_size, args.batch_size, args.accumulation_steps, args.output.name))
        if args.input_size > 192 or (args.input_size == 224 and args.batch_size > 2):
            raise torch.cuda.OutOfMemoryError('CUDA out of memory')
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'training.json').write_text('[{"optimizer_updates": 7}]', encoding='utf-8')
        return {'validation': {'optimizer_updates': 7}}

    monkeypatch.setattr(training, 'train', train)
    monkeypatch.setattr(experiments, 'measure_latency', lambda *_args: {'p50_ms': 1., 'p95_ms': 2.})
    monkeypatch.setattr(experiments, 'build_report', lambda _metadata, _history, _rows, _labels, _config, _identity, **keywords: keywords)
    report = experiments.run(root / CONFIG, root / 'artifacts/experiments/run-1', root=root, execute=True)
    assert seen == [(224, 4, 2, 'attempt-1'), (224, 2, 4, 'attempt-2'), (192, 4, 2, 'attempt-3')]
    assert [item['outcome'] for item in report['attempts']] == ['out_of_memory', 'out_of_memory', 'trained']
    assert json.loads((root / 'artifacts/experiments/run-1/attempt-1/attempt.json').read_text(encoding='utf-8'))['outcome'] == 'out_of_memory'


@pytest.mark.parametrize('fallbacks, match', [
    ([{'rate': 1}], '只能包含'),
    ([{'input_size': 32, 'batch_size': 2, 'accumulation_steps': 2}], '不小于 64'),
    ([{'input_size': 192, 'batch_size': 2, 'accumulation_steps': 1}], '有效批量不变'),
    ([{'input_size': 256, 'batch_size': 2, 'accumulation_steps': 2}], '先在同一分辨率减小微批'),
    ([{'batch_size': 2, 'accumulation_steps': 2}], '先在同一分辨率减小微批'),
])
def test_fallbacks_must_keep_the_effective_batch_and_reduce_memory(tmp_path, fallbacks, match):
    root, _, _ = build_root(tmp_path)
    config = json.loads((root / CONFIG).read_text(encoding='utf-8'))
    config['train']['fallbacks'] = fallbacks
    write_json(root / CONFIG, config)
    with pytest.raises(ValueError, match=match):
        experiments.load_config(root / CONFIG, root=root)


def test_baseline_comparison_reports_regressions():
    def report(macro, rust, village):
        return {'experiment': 'candidate', 'identity': {'dataset_identity': 'd', 'content_sha256': {}},
                'development_set': {'macro_f1': macro, 'per_class': {'a': {}, 'b': {}}},
                'focus_class_recall': {'recall': rust}, 'worst_class_recall': {'recall': rust},
                'plantvillage': {'present': village, 'macro_f1': macro}, 'cpu_latency': None}

    baseline = {**report(.9, .8, True), 'experiment': 'baseline'}
    compared = experiments.compare_with_baseline(report(.91, .7, True), baseline)
    assert compared['difference'] == {'development_macro_f1': pytest.approx(.01), 'focus_class_recall': pytest.approx(-.1),
                                      'worst_class_recall': pytest.approx(-.1), 'plantvillage_macro_f1': pytest.approx(.01)}
    assert compared['regressed'] == {'development_macro_f1': False, 'focus_class_recall': True,
                                     'worst_class_recall': True, 'plantvillage_macro_f1': False}
    assert 'plantvillage_macro_f1' not in experiments.compare_with_baseline(report(.9, .8, False), baseline)['difference']
    with pytest.raises(ValueError, match='不能比较'):
        experiments.compare_with_baseline({**report(.9, .8, True), 'identity': {'dataset_identity': 'e', 'content_sha256': {}}}, baseline)


def flatten(value, prefix=()):
    """把嵌套的配置摊平成路径到值的映射，便于逐项比较。"""
    if isinstance(value, dict):
        return {path: item for key, part in value.items() for path, item in flatten(part, (*prefix, key)).items()}
    if isinstance(value, list):
        return {path: item for index, part in enumerate(value) for path, item in flatten(part, (*prefix, index)).items()}
    return {prefix: value}


def test_c0_and_e1_differ_only_in_resolution_settings():
    configs = experiments.ROOT / 'configs/experiments'
    c0 = json.loads((configs / 'maize-c0-clean-baseline.json').read_text(encoding='utf-8'))
    e1 = json.loads((configs / 'maize-e1-resolution.json').read_text(encoding='utf-8'))
    left, right = flatten(c0), flatten(e1)
    changed = {path for path in left.keys() | right.keys() if left.get(path) != right.get(path)}
    # 差异白名单：除实验名和说明外，只有分辨率及其直接相关项（微批、累积步数、回退分辨率）可以不同。
    allowed = {('train', 'input_size'), ('train', 'batch_size'), ('train', 'accumulation_steps')}
    assert all(path[:2] in allowed or path[:2] == ('train', 'fallbacks')
               for path in changed - {('experiment',), ('purpose',)})
    assert ('train', 'input_size') in changed and any(path[:2] == ('train', 'fallbacks') for path in changed)
    assert (c0['train']['input_size'], e1['train']['input_size']) == (224, 384)
    assert c0['train']['fallbacks'] == []
    chain = experiments.attempt_chain(e1['train'])
    assert [(size, batch) for size, batch, _ in chain] == [(384, 4), (384, 2), (320, 4), (320, 2)]
    assert all(batch * accumulation == 32 for _, batch, accumulation in chain)
    for config in (c0, e1):
        assert experiments.load_config(configs / f"{config['experiment']}.json")[1]
        assert config['dataset']['path'] == 'data/datasets/disease/maize/v20261222-02'
        assert config['train']['train_loss'] == 'ce' and config['train']['architecture'] == 'convnext_tiny'
        assert config['sampling']['exposure'] == {'power': 0.5, 'max_ratio': 4,
                                                  'max_image_draws_per_epoch': 2, 'max_group_draws_per_epoch': 8}


def test_command_line_entry(tmp_path, capsys):
    root, _, _ = build_root(tmp_path)
    output = root / 'artifacts/experiments/run-1'
    arguments = ['--config', str(root / CONFIG), '--output', str(output)]
    experiments.main(arguments, root=root)
    assert json.loads(capsys.readouterr().out)['experiment'] == 'maize-c0-clean-baseline'
    assert not output.exists()
    output.mkdir()
    with pytest.raises(SystemExit, match='拒绝运行：.*实验目录已存在'):
        experiments.main(arguments, root=root)

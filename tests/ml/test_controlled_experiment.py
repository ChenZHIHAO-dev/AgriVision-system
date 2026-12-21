"""配置驱动的受控实验入口：清单内容、训练准入记录、新实验目录、执行身份、显存回退和报告。全部用临时目录，不需要显卡。"""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from PIL import Image
import pytest
import torch

from ml.agrivision_ml import controlled_experiment as experiments
from ml.agrivision_ml import dataset_admission as admissions
from ml.agrivision_ml import inference, train as training
from ml.agrivision_ml.frozen_dataset import ADMISSION_RECORD, FREEZE_RECORD, REQUIRED_FILES, file_sha256
from ml.agrivision_ml.preprocessing.image_sources import ImageSourceReader


REVIEWER = 'controlled-experiment-test-reviewer'
VERSION = 'v20261222-04'
DATASET = f'data/datasets/disease/maize/{VERSION}'
# manifest.jsonl 每行的字段名；path 相对于仓库根目录，组用查重合并后的 group_near。
FIELDS = {'group': 'group_near', 'source': 'source_version', 'split': 'usage'}
# 冻结记录列出的文件：四个必需文件加上清单目录里的其他文件。
LISTED_FILES = (*REQUIRED_FILES, 'evaluation-list-map.jsonl', 'fingerprint-gap.jsonl')
CONFIG = 'configs/experiments/maize-c0-clean-baseline.json'
E1 = 'configs/experiments/maize-e1-resolution.json'
# 归档行的成员与裁剪框：frame.png 左半是红色、右半是蓝色，裁剪框只取右半。
FRAME, LEAF, HELD, CROP = 'photos/frame.png', 'photos/leaf.png', 'photos/held.png', '[32,0,64,32]'
RED, BLUE = (200, 30, 30), (30, 30, 200)
CHECKS = {'review_rule_passed': True, 'review_evidence_sufficient': True, 'no_unresolved_opposition': True,
          'license_allows': True, 'label_in_class_table': True, 'organ_matches': True, 'quality_ok': True,
          'no_unresolved_conflict': True, 'not_near_protected_image': True}
REAL_EXECUTED_SOURCES = experiments.executed_sources
# 本进程里的模块来自真实仓库；进程内的测试把“已加载模块的文件”指向临时仓库里的副本，
# 真实的核对由专门的测试和子进程命令行测试覆盖。
SOURCE_TREE = {}


@pytest.fixture(autouse=True)
def accepted_reviewers(monkeypatch):
    # 审核者名单只由 ml/agrivision_ml/review.py 读取；这里配置一个合成的审核者，测试不写任何真实标识。
    monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', REVIEWER)
    SOURCE_TREE.clear()
    monkeypatch.setattr(experiments, 'executed_sources', lambda: {
        name: (SOURCE_TREE['root'] / name).resolve() for name in experiments.CODE} if SOURCE_TREE
        else REAL_EXECUTED_SOURCES())


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rows_of(dataset):
    return [json.loads(line) for line in (dataset / 'manifest.jsonl').read_text(encoding='utf-8').splitlines()]


def stamp(dataset):
    """清单内容变了之后，重新写出与之一致的冻结记录（测试内部使用）。"""
    freeze = read_json(dataset / FREEZE_RECORD)
    freeze['files_sha256'] = {name: file_sha256(dataset / name) for name in LISTED_FILES}
    write_json(dataset / FREEZE_RECORD, freeze)


def rescan_of(rows):
    """按清单行写出构建脚本会写的 splits.json 和 rescan.json。"""
    by_usage = {usage: [row['sample_id'] for row in rows if row['usage'] == usage] for usage in ('train', 'dev', 'reference')}
    return (
        {'dataset': f'disease/maize/{VERSION}', 'diagnostic': False, 'training_admission': False,
         'training_allowed': False, **by_usage},
        {'diagnostic': False, 'protection_holds': [], 'development_exposure': [],
         'scans': [{'scan': f'train x {name}', 'left_rows': len(by_usage['train']), 'hits': []}
                   for name in ('sealed_test', 'train')]
         + [{'scan': f'dev x {name}', 'left_rows': len(by_usage['dev']), 'hits': []} for name in ('sealed_test',)],
         'checks': {'train_hits_protected_images': 0, 'registered_alias_hits_in_external_evaluation_lists': 0,
                    'train_internal_near_pairs_outside_one_group': 0,
                    'original_capture_groups_split_among_training_rows': 0, 'train_dev_group_crossings': 0,
                    'excluded_or_quarantined_rows_in_train': 0,
                    'images_without_fingerprint': {'training_side': 0, 'development': 0, 'protected': {}}}})


def build_root(tmp_path, *, archive=True):
    """一个最小的仓库：历史归档、图片、带冻结记录（未签发准入）的清单目录和一份实验配置。"""
    root = tmp_path / 'repo'
    (root / 'artifacts/experiments').mkdir(parents=True)
    # 执行身份要给实际执行的源码计算哈希，所以把模型源码复制进临时仓库。
    shutil.copytree(experiments.ROOT / 'ml/agrivision_ml', root / 'ml/agrivision_ml',
                    ignore=shutil.ignore_patterns('__pycache__'))
    SOURCE_TREE['root'] = root
    with zipfile.ZipFile(root / 'artifacts/history.zip', 'w'):
        pass
    source = root / 'inputs/source.csv'
    source.parent.mkdir()
    source.write_text('id\n', encoding='utf-8')
    weights = root / 'weights.pth'
    weights.write_bytes(b'initialization')
    write_json(root / 'configs/labels/synthetic.json', {'crop': 'maize', 'labels': {'a': 'A', 'b': 'B'}})
    images = root / 'images'
    images.mkdir()
    records = []
    archives = root / 'data'
    archives.mkdir()

    def add(label, group, split, source, *, status=None, reviewed=True, member=None, crop_box=None):
        if member:
            # 归档成员：path 写作 <archive>!/<member>，sha256 是成员字节的哈希，裁剪框是原图坐标。
            path = f'data/photos.zip!/{member}'
        else:
            path = images / f'{len(records)}.png'
            Image.new('RGB', (64, 64), (60 + len(records), 90, 100)).save(path)
            path = f'images/{path.name}'
        trainable = split == 'train'
        record = {'path': path, 'label': label, 'group': group, 'split': split, 'source': source,
                  'sha256': (hashlib.sha256(zipfile.ZipFile(root / 'data/photos.zip').read(member)).hexdigest()
                             if member else file_sha256(root / path)), 'sample_id': f'sample-{len(records)}',
                  'status': status or ('accepted_proxy' if trainable else 'pending'),
                  'trainable': trainable, 'trainable_checks': dict(CHECKS), 'blind_reviewed': reviewed,
                  'diagnostic': False, 'archive': 'data/photos.zip' if member else 'unknown',
                  'member': member or 'unknown', 'crop_box': crop_box or 'unknown',
                  'group_declared': 'declared-' + group, 'collection_group': 'unknown'}
        records.append({FIELDS.get(key, key): value for key, value in record.items()})
        return record

    if archive:
        with zipfile.ZipFile(archives / 'photos.zip', 'w') as bundle:
            frame = Image.new('RGB', (64, 32), RED)
            frame.paste(Image.new('RGB', (32, 32), BLUE), (32, 0))
            buffer = archives / 'frame.png'
            frame.save(buffer)
            bundle.write(buffer, FRAME)
            buffer.unlink()
            leaf = Image.new('RGB', (48, 40), (20, 160, 60))
            buffer = archives / 'leaf.png'
            leaf.save(buffer)
            bundle.write(buffer, LEAF)
            buffer.unlink()
            buffer = archives / 'held.png'
            Image.new('RGB', (24, 24), (120, 120, 120)).save(buffer)
            bundle.write(buffer, HELD)
            buffer.unlink()
    add('a', 'fieldplant-group', 'train', 'fieldplant-rf-v11', member=FRAME, crop_box=CROP)
    add('a', 'plantwild-group', 'train', 'plantwild_v1', member=LEAF)
    for index in range(0, 6):
        add('a', f'pv-train-{index}', 'train', 'plantvillage-maize')
    for index in range(4):
        add('a', f'field-train-{index // 2}', 'train', 'pretoria-field')
    for index in range(5):
        add('b', f'pv-b-train-{index}', 'train', 'plantvillage-maize')
    for index in range(3):
        add('a', f'pv-dev-{index}', 'dev', 'plantvillage-maize', status='pending', reviewed=False)
    for index in range(3):  # Pretoria 的开发验证图片属于同一个组
        add('a', 'pretoria-dev-session', 'dev', 'pretoria-field', status='accepted_proxy')
    for index in range(4):
        add('b', f'pv-b-dev-{index}', 'dev', 'plantvillage-maize', status='pending', reviewed=False)
    add('b', 'pretoria-dev-session', 'dev', 'pretoria-field', status='accepted_proxy')
    add('a', 'held-dev', 'dev', 'plantwild_v1', status='quarantine', member=HELD)
    records.append({'usage': 'reference', 'path': 'images/never-opened.png', 'sample_id': 'reference-1'})
    config = read_json(experiments.ROOT / CONFIG)
    config.update(label_file='configs/labels/synthetic.json', labels=['a', 'b'], data_root='.')
    config['pretrained'] = {'path': 'weights.pth', 'sha256': file_sha256(weights)}
    config['train'].update(input_size=64, batch_size=2, accumulation_steps=2, device='cpu', epochs=1)
    config['report']['recall_label'] = 'a'
    write_json(root / CONFIG, config)
    write_json(root / E1, {**read_json(experiments.ROOT / E1), 'label_file': 'configs/labels/synthetic.json',
                           'labels': ['a', 'b'], 'data_root': '.', 'pretrained': config['pretrained'],
                           'report': {**config['report'], 'recall_label': 'a'}})
    dataset = root / DATASET
    dataset.mkdir(parents=True)
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records), encoding='utf-8')
    for name in ('evaluation-list-map.jsonl', 'fingerprint-gap.jsonl'):
        (dataset / name).write_text('', encoding='utf-8')
    splits, rescan = rescan_of(records)
    write_json(dataset / 'splits.json', splits)
    write_json(dataset / 'rescan.json', rescan)
    write_json(dataset / 'stats.json', {})
    write_json(dataset / 'provenance.json', {
        'dataset': f'disease/maize/{VERSION}', 'diagnostic': False, 'training_admission': False, 'identity': 'd' * 64,
        'inputs': [{'role': 'source', 'path': 'inputs/source.csv', 'sha256': file_sha256(source)}]})
    # 构建脚本写出的冻结记录：已冻结，不准入训练，没有方法审批。
    write_json(dataset / FREEZE_RECORD, {
        'frozen': True, 'version': VERSION, 'training_allowed': False, 'method_approval': None,
        'files_sha256': {name: file_sha256(dataset / name) for name in LISTED_FILES}})
    return root, dataset


def admit(root, configs=(CONFIG,), *, decision='approved', reviewer=REVIEWER, identity=None):
    """正式准入：导出待签发身份，审核者签发，追加准入记录。返回导出文件和签发凭据的路径。"""
    exported, receipt = root / 'docs/local/export.json', root / 'docs/local/receipt.json'
    document = admissions.export([root / name for name in configs], root=root)
    write_json(exported, document)
    write_json(receipt, {'decision': decision, 'reviewer': reviewer, 'conditions_satisfied': True,
                         'identity': identity or document['identity'], 'conditions': '按导出的数值执行'})
    return admissions.sign(exported, receipt, root=root), exported, receipt


def unexpected(*_args, **_keywords):
    raise AssertionError('training must not start')


def refused(root, output, monkeypatch, match, *, created=False, precheck=False):
    """入口拒绝运行：没有新建实验目录，也没有进入训练。precheck 为真时连不带 --execute 的检查也拒绝。"""
    if monkeypatch is not None:
        monkeypatch.setattr(training, 'train', unexpected)
    with pytest.raises((PermissionError, ValueError, OSError), match=match):
        experiments.run(root / CONFIG, output, root=root, execute=not precheck)
    assert output.exists() is created


def plan_of(root, output, config=CONFIG):
    return experiments.run(root / config, output, root=root)


class TinyNetwork(torch.nn.Module):
    def __init__(self, *_args, **_keywords):
        super().__init__()
        self.classifier = torch.nn.Linear(3, 2)

    def forward(self, images):
        return self.classifier(images.mean((2, 3)))


def test_missing_manifest_is_refused_without_falling_back_to_another_one(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    # 旁边留一份旧式清单，入口不能改用它。
    (root / 'data/maize/prepared').mkdir(parents=True)
    (root / 'data/maize/prepared/manifest.csv').write_text('path,label,group,sha256,split\n', encoding='utf-8')
    (dataset / 'manifest.jsonl').unlink()
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '清单目录缺少 manifest.jsonl', precheck=True)
    shutil.rmtree(dataset)
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '清单目录不存在', precheck=True)


def test_builder_output_is_a_frozen_candidate_that_is_refused_until_signed(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    freeze = read_json(dataset / FREEZE_RECORD)
    assert freeze['training_allowed'] is False and freeze['method_approval'] is None
    assert read_json(dataset / 'provenance.json')['training_admission'] is False
    # 签发之前：只读检查能给出每轮各类别的抽取次数，并如实报告未获准；执行则被拒绝，也没有新建目录。
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')
    assert plan['admission'] == {'admitted': False, 'records': 0, 'record': None, 'approval': None,
                                 'reason': f'清单目录没有训练准入记录 {ADMISSION_RECORD}，训练未获独立审核者签发'}
    assert plan['class_draws']['a']['planned_draws_per_epoch'] == 9 and plan['class_draws']['b']['planned_draws_per_epoch'] == 8
    assert not (root / 'artifacts/experiments/disease_classification/maize/run-0').exists()
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '清单未获准训练：.*没有训练准入记录')
    # 准入不改写任何已冻结的文件，只追加一份准入记录。
    before = {path.name: path.read_bytes() for path in dataset.iterdir()}
    record, exported, receipt = admit(root)
    assert {path.name: path.read_bytes() for path in dataset.iterdir() if path.name != ADMISSION_RECORD} == before
    assert read_json(exported)['kind'] == 'awaiting_signature'
    saved = [json.loads(line) for line in (dataset / ADMISSION_RECORD).read_text(encoding='utf-8').splitlines()]
    assert saved == [record] and record['schema'] == admissions.RECORD_SCHEMA
    assert record['approval'] == read_json(receipt) and record['export'] == read_json(exported)
    document = record['export']
    assert document['dataset']['version'] == VERSION and document['dataset']['dataset_identity'] == 'd' * 64
    assert set(document['dataset']['content_sha256']) == {*LISTED_FILES, FREEZE_RECORD}
    experiment = document['experiments'][0]
    assert experiment['experiment'] == 'maize-c0-clean-baseline' and experiment['config_sha256'] == file_sha256(root / CONFIG)
    assert set(experiment['code_sha256']) == set(experiments.CODE) and 'ml/agrivision_ml/dataset_admission.py' in experiment['code_sha256']
    assert 'ml/agrivision_ml/preprocessing/__init__.py' in experiment['code_sha256']
    assert experiment['plan']['class_draws']['a']['planned_draws_per_epoch'] == 9
    assert 'distillation_data' not in ' '.join(experiment['code_sha256'])
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')
    assert plan['admission']['admitted'] is True and plan['admission']['record'] == 1
    assert plan['admission']['approval']['reviewer'] == REVIEWER
    # 第二次签发（例如另一个实验）追加记录，第一条原样保留。
    admit(root, configs=(E1,))
    assert len((dataset / ADMISSION_RECORD).read_text(encoding='utf-8').splitlines()) == 2
    assert [json.loads(line) for line in (dataset / ADMISSION_RECORD).read_text(encoding='utf-8').splitlines()][0] == record


@pytest.mark.parametrize('fault, match', [
    ('not_frozen', '没有把 frozen 标为 true，清单未冻结'),
    ('no_record', f'缺少 {FREEZE_RECORD}'),
    ('allowed_flag_flipped', 'training_allowed 须为 false.*不能改写冻结记录'),
    ('approval_in_freeze', 'method_approval 须为空.*不能改写冻结记录'),
    ('provenance_admission', f'provenance.json 的 training_admission 不是构建脚本写出的 false'),
    ('diagnostic_provenance', 'provenance.json 的 diagnostic 不是 false'),
    ('diagnostic_row', '第 2 行带有诊断标记'),
    ('diagnostic_splits', 'splits.json 带有诊断标记'),
    ('content', 'manifest.jsonl 的内容与冻结记录的哈希不一致'),
    ('input', '输入文件与 provenance.json 记录的哈希不一致'),
    ('identity', 'identity 必须是非空字符串'),
    ('version', '记录的版本与配置'),
    ('splits_rows', 'splits.json 的 dev 与清单中用途为 dev 的行不一致'),
    ('rescan_hit', 'rescan.json 的 train_hits_protected_images 不为 0'),
    ('rescan_fingerprint', 'rescan.json 记录有图片缺少指纹'),
    ('rescan_rows', 'rescan.json 的 train x train 扫描行数与清单的用途行数不一致'),
    ('rescan_hold', 'rescan.json 扣留的训练侧图片出现在用途为 train 的行里'),
    ('train_not_trainable', '用途是 train，但不可训练'),
    ('train_pending_status', "审核状态 'pending'"),
    ('train_failed_check', '用途是 train，但不可训练'),
    ('archive_missing', '的归档不存在'),
    ('archive_path_mismatch', 'path 与 archive、member 不一致'),
    ('crop_box_invalid', 'crop_box 须是'),
    ('member_unsafe', '成员路径不安全'),
])
def test_content_faults_are_refused_by_the_read_only_check(tmp_path, monkeypatch, fault, match):
    root, dataset = build_root(tmp_path)
    admit(root)  # 已签发的准入记录不能越过内容问题。
    rows = rows_of(dataset)
    freeze, provenance = read_json(dataset / FREEZE_RECORD), read_json(dataset / 'provenance.json')
    splits, rescan = read_json(dataset / 'splits.json'), read_json(dataset / 'rescan.json')
    if fault == 'not_frozen':
        freeze['frozen'] = False
    elif fault == 'no_record':
        (dataset / FREEZE_RECORD).unlink()
    elif fault == 'allowed_flag_flipped':
        freeze['training_allowed'] = True  # 手工改写冻结记录不能获得准入
    elif fault == 'approval_in_freeze':
        freeze['method_approval'] = {'decision': 'approved', 'reviewer': REVIEWER}
    elif fault == 'provenance_admission':
        provenance['training_admission'] = True
    elif fault == 'diagnostic_provenance':
        provenance['diagnostic'] = True
    elif fault == 'diagnostic_row':
        rows[1]['diagnostic'] = True
    elif fault == 'diagnostic_splits':
        splits['diagnostic'] = True
    elif fault == 'content':
        rows.append({'usage': 'train', 'path': 'images/0.png', 'label': 'a', 'group_near': 'late', 'sha256': '0' * 64,
                     'source_version': 'plantvillage-maize', 'sample_id': 'late', 'status': 'accepted_proxy',
                     'trainable': True, 'trainable_checks': dict(CHECKS), 'blind_reviewed': True, 'diagnostic': False})
    elif fault == 'input':
        (root / 'inputs/source.csv').write_text('changed\n', encoding='utf-8')
    elif fault == 'identity':
        del provenance['identity']
    elif fault == 'version':
        freeze['version'] = 'v20261221-01'
    elif fault == 'splits_rows':
        splits['dev'].pop()
    elif fault == 'rescan_hit':
        rescan['checks']['train_hits_protected_images'] = 2
    elif fault == 'rescan_fingerprint':
        rescan['checks']['images_without_fingerprint']['training_side'] = 1
    elif fault == 'rescan_rows':
        rescan['scans'][1]['left_rows'] += 1
    elif fault == 'rescan_hold':
        rescan['protection_holds'] = [{'train': 'sample-0', 'kind': 'direct', 'hits': []}]
    elif fault == 'train_not_trainable':
        rows[0]['trainable'] = False
    elif fault == 'train_pending_status':
        rows[0]['status'] = 'pending'
    elif fault == 'train_failed_check':
        rows[0]['trainable_checks']['license_allows'] = False
    elif fault == 'archive_missing':
        (root / 'data/photos.zip').unlink()
    elif fault == 'archive_path_mismatch':
        rows[0]['path'] = 'data/other.zip!/photos/frame.png'
    elif fault == 'crop_box_invalid':
        rows[0]['crop_box'] = '[40,0,20,32]'
    else:
        rows[0]['member'] = '../etc/passwd'
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    write_json(dataset / 'provenance.json', provenance)
    write_json(dataset / 'splits.json', splits)
    write_json(dataset / 'rescan.json', rescan)
    if fault != 'no_record':
        write_json(dataset / FREEZE_RECORD, freeze)
    if fault not in ('no_record', 'content'):
        stamp(dataset)  # 改动之后重新冻结，拒绝的原因才是内容问题而不是哈希不一致
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, match, precheck=True)


def test_admission_record_must_cover_this_exact_run(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    admit(root, configs=(E1,))  # 只为 E1 签发：C0 不能借用
    assert '没有为这个实验签发' in plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')['admission']['reason']
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '清单未获准训练：.*不覆盖本次运行的身份')
    admit(root)
    assert plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')['admission']['admitted'] is True
    # 签发之后源码有了一行改动：旧批准不再覆盖当前的源码。
    (root / 'ml/agrivision_ml/sampling.py').write_text('# changed after review\n', encoding='utf-8')
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-2', monkeypatch, '不覆盖本次运行的身份')
    # 旧的导出文件也不能再用来签发。
    with pytest.raises(admissions.AdmissionRefused, match='请重新导出后再签发'):
        admissions.sign(root / 'docs/local/export.json', root / 'docs/local/receipt.json', root=root)


@pytest.mark.parametrize('change', ['config', 'weights', 'manifest'])
def test_admission_is_bound_to_the_config_weights_and_manifest_content(tmp_path, monkeypatch, change):
    root, dataset = build_root(tmp_path)
    admit(root)
    if change == 'config':
        config = read_json(root / CONFIG)
        config['train']['seed'] = 43
        write_json(root / CONFIG, config)
    elif change == 'weights':
        (root / 'weights.pth').write_bytes(b'replaced')
        refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '初始化权重的内容与配置记录的哈希不一致',
                precheck=True)
        return
    else:
        rows = rows_of(dataset)
        rows[0]['group_declared'] = 'changed'
        (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        stamp(dataset)
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '不覆盖本次运行的身份')


def test_invalid_or_conflicting_admission_records_pause_the_entry(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    admit(root)
    lines = (dataset / ADMISSION_RECORD).read_text(encoding='utf-8').splitlines()
    record = json.loads(lines[0])
    # 凭据的 identity 与导出内容不一致：签发时就拒绝，不写记录。
    with pytest.raises(admissions.AdmissionRefused, match='签发凭据无效'):
        admit(root, identity={'dataset': {}, 'experiments': []})
    for bad, message in ((json.dumps({**record, 'approval': {**record['approval'], 'decision': 'rejected'}}), '不是有效的批准'),
                         (json.dumps({**record, 'approval': {**record['approval'], 'reviewer': 'someone-else'}}), '不是有效的批准'),
                         ('{"schema": "agrivision-training-admission-record/1"}', '记录不完整'),
                         ('{not json', '不是合法的 JSON')):
        (dataset / ADMISSION_RECORD).write_text('\n'.join([*lines, bad]) + '\n', encoding='utf-8')
        refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, message)
    # 签发之后更换了审核者名单：记录不再有效，暂停。
    (dataset / ADMISSION_RECORD).write_text('\n'.join(lines) + '\n', encoding='utf-8')
    monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', 'some-other-reviewer')
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-2', monkeypatch, '不是有效的批准.*暂停')
    # 审核者标识不在名单内时，签发本身就拒绝。
    monkeypatch.setenv('AGRIVISION_REVIEWER_IDS', REVIEWER)
    with pytest.raises(admissions.AdmissionRefused, match='签发凭据无效'):
        admit(root, reviewer='some-other-reviewer')


def test_admission_command_line_never_writes_into_the_dataset(tmp_path, capsys):
    root, dataset = build_root(tmp_path)
    with pytest.raises(SystemExit, match='不能写进清单目录'):
        admissions.main(['export', '--config', CONFIG, '--out', str(dataset / 'export.json')], root=root)
    assert not (dataset / 'export.json').exists() and not (dataset / ADMISSION_RECORD).exists()
    admissions.main(['export', '--config', CONFIG, '--config', E1, '--out', 'docs/local/both.json'], root=root)
    document = read_json(root / 'docs/local/both.json')
    assert [item['experiment'] for item in document['experiments']] == ['maize-c0-clean-baseline', 'maize-e1-resolution']
    write_json(root / 'docs/local/receipt.json', {'decision': 'approved', 'reviewer': REVIEWER,
                                                 'conditions_satisfied': True, 'identity': document['identity']})
    admissions.main(['sign', '--export', 'docs/local/both.json', '--receipt', 'docs/local/receipt.json'], root=root)
    assert plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0', E1)['admission']['admitted'] is True
    assert plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')['admission']['admitted'] is True
    write_json(root / 'docs/local/receipt.json', {'decision': 'approved', 'reviewer': REVIEWER,
                                                 'conditions_satisfied': True, 'identity': {}})
    with pytest.raises(SystemExit, match='拒绝：.*签发凭据无效'):
        admissions.main(['sign', '--export', 'docs/local/both.json', '--receipt', 'docs/local/receipt.json'], root=root)
    assert len((dataset / ADMISSION_RECORD).read_text(encoding='utf-8').splitlines()) == 1


def test_freeze_record_lists_the_files_and_their_hashes(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    freeze = read_json(dataset / FREEZE_RECORD)
    del freeze['files_sha256']['evaluation-list-map.jsonl']  # 必需文件之外的文件可以不列出
    write_json(dataset / FREEZE_RECORD, freeze)
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')
    assert set(plan['identity']['content_sha256']) == set(LISTED_FILES) - {'evaluation-list-map.jsonl'} | {FREEZE_RECORD}
    # (登记的条目, 是否把该文件从磁盘移走, 期望的拒绝原因)。
    cases = (('stats.json', False, '必须列出'), ('evaluation-list-map.jsonl', True, '列出的文件不存在'),
             ('nested/splits.json', False, '条目无效'), (FREEZE_RECORD, False, '条目无效'),
             (ADMISSION_RECORD, False, '条目无效'))
    for name, removed, message in cases:
        altered = json.loads(json.dumps(freeze))
        if name == 'stats.json':
            del altered['files_sha256'][name]
        else:
            altered['files_sha256'][name] = '0' * 64
        write_json(dataset / FREEZE_RECORD, altered)
        if removed:
            (dataset / name).unlink()
        refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, message, precheck=True)
        if removed:
            (dataset / name).write_text('', encoding='utf-8')
    (dataset / 'rescan.json').write_text('{}', encoding='utf-8')
    restored = json.loads(json.dumps(freeze))
    restored['files_sha256']['rescan.json'] = '0' * 64
    write_json(dataset / FREEZE_RECORD, restored)
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-2', monkeypatch, 'rescan.json 的内容与冻结记录的哈希不一致',
            precheck=True)


def test_rows_are_selected_by_usage_and_grouped_by_the_merged_group(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    rows = rows_of(dataset)
    # 同一组在 usage 上分开出现在 train 和 dev 时必须拒绝；原来的 split 字段不参与筛选。
    rows[0]['split'], rows[-2]['split'] = 'val', 'train'
    rows[0]['group_declared'] = rows[-2]['group_declared'] = 'shared-declared-group'
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    stamp(dataset)
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')
    assert (plan['train_images'], plan['development_images']) == (17, 12)
    assert plan['identity']['content_sha256']['manifest.jsonl'] == file_sha256(dataset / 'manifest.jsonl')
    rows[-2]['group_near'] = rows[0]['group_near']
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    stamp(dataset)
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '同时出现在训练和开发划分中', precheck=True)


def test_changed_initialization_weights_are_refused(tmp_path, monkeypatch):
    root, _ = build_root(tmp_path)
    admit(root)
    (root / 'weights.pth').write_bytes(b'replaced')
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '初始化权重的内容与配置记录的哈希不一致',
            precheck=True)


@pytest.mark.parametrize('archived', [False, True])
def test_used_experiment_directory_is_refused(tmp_path, monkeypatch, archived):
    root, _ = build_root(tmp_path)
    admit(root)
    output = root / 'artifacts/experiments/disease_classification/maize/used'
    output.parent.mkdir(parents=True)
    if archived:
        with zipfile.ZipFile(root / 'artifacts/history.zip', 'a') as archive:
            archive.writestr('artifacts/experiments/disease_classification/maize/used/report.json', '{}')
        match = '历史归档中已经用过'
    else:
        output.mkdir()  # 空目录同样算已使用
        match = '实验目录已存在'
    refused(root, output, monkeypatch, match, created=not archived)
    (root / 'artifacts/history.zip').unlink()
    refused(root, root / 'artifacts/experiments/disease_classification/maize/other', monkeypatch, '无法确认实验名没有用过')


def test_output_directory_must_be_inside_the_configured_output_root(tmp_path, monkeypatch):
    root, _ = build_root(tmp_path)
    admit(root)
    # artifacts/experiments/ 之下、但不在配置的 output_root 之内的目录不能用作实验目录。
    refused(root, root / 'artifacts/experiments/elsewhere/run-1', monkeypatch, '须位于配置的 output_root')
    refused(root, root / 'artifacts/experiments/disease_classification/maize', monkeypatch, '须位于配置的 output_root')
    plan = plan_of(root, root / 'artifacts/experiments/elsewhere/run-1')
    assert '须位于配置的 output_root' in plan['output']['problem'] and plan['admission']['admitted'] is True


def test_plan_prints_class_draws_and_admission_and_starts_nothing(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    before = {path.name: path.read_bytes() for path in dataset.iterdir()}
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-1')
    assert not (root / 'artifacts/experiments/disease_classification/maize/run-1').exists()
    assert before == {path.name: path.read_bytes() for path in dataset.iterdir()}  # 入口不把任何标记置为真
    assert plan['classes'] == 2 and plan['train_images'] == 17 and plan['development_images'] == 12
    assert plan['effective_batch'] == 4 and plan['optimizer_updates_per_epoch'] == 5
    assert plan['output'] == {'path': str(root / 'artifacts/experiments/disease_classification/maize/run-1'), 'problem': None}
    cells = {(cell['label'], cell['source']): cell for cell in plan['max_draws_per_epoch']}
    assert set(cells) == {('a', 'plantvillage-maize'), ('a', 'pretoria-field'), ('a', 'plantwild_v1'),
                          ('a', 'fieldplant-rf-v11'), ('b', 'plantvillage-maize')}
    assert cells['a', 'pretoria-field']['max_draws_per_image'] == 2 and cells['a', 'pretoria-field']['effective_groups'] == 2
    assert plan['class_draws']['a']['images'] == 12 and plan['class_draws']['b']['images'] == 5
    assert plan['class_draws']['a']['budget_draws_per_epoch'] == 9 and plan['class_draws']['b']['budget_draws_per_epoch'] == 8
    assert plan['class_draws']['b']['shortfall_per_epoch'] == 0 and plan['class_draws']['a']['shortfall_per_epoch'] == 0
    assert plan['identity']['config_sha256'] == file_sha256(root / CONFIG)
    assert plan['identity']['inputs']['pretrained']['sha256'] == file_sha256(root / 'weights.pth')
    assert set(plan['identity']['code_sha256']) == set(experiments.CODE)
    assert 'ml/agrivision_ml/review.py' in plan['identity']['code_sha256']
    assert all(name.startswith('ml/agrivision_ml/') for name in plan['identity']['code_sha256'])


def test_archived_and_cropped_rows_reach_preflight_training_and_latency_as_the_same_crop(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    admit(root)
    checked = experiments.preflight(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-1', root=root)
    cropped = [row for row in checked['rows'] if row['crop_box']]
    assert len(cropped) == 1 and cropped[0]['member'] == FRAME and cropped[0]['archive'] == 'data/photos.zip'
    assert json.loads(cropped[0]['crop_box']) == [32, 0, 64, 32]
    plain = [row for row in checked['rows'] if row['label'] == 'a' and not row['archive']][0]
    assert plain['archive'] == '' and plain['crop_box'] == ''
    seen, phase = [], {'now': 'training'}

    original = ImageSourceReader.image

    def spy(self, row, **keywords):
        image = original(self, row, **keywords)
        seen.append((phase['now'], row['member'], image.size, image.getpixel((image.width - 1, image.height // 2))))
        return image

    monkeypatch.setattr(ImageSourceReader, 'image', spy)
    monkeypatch.setattr(training, 'build_model', TinyNetwork)
    monkeypatch.setattr(inference, 'build_model', TinyNetwork)
    measure = experiments.measure_latency

    def latency(*args):
        phase['now'] = 'latency'
        return measure(*args)

    monkeypatch.setattr(experiments, 'measure_latency', latency)
    output = root / 'artifacts/experiments/disease_classification/maize/run-1'
    report = experiments.run(root / CONFIG, output, root=root, execute=True)
    # 训练器收到的清单保留了归档、成员路径和裁剪框，没有退回去读整张原图的路径。
    with (output / 'manifest.csv').open(encoding='utf-8') as stream:
        written = list(csv.DictReader(stream))
    row = next(item for item in written if item['sample_id'] == cropped[0]['sample_id'])
    assert (row['archive'], row['member'], row['crop_box']) == ('data/photos.zip', FRAME, CROP)
    assert next(item for item in written if item['sample_id'] == plain['sample_id'])['archive'] == ''
    # 裁剪框取的是右半边：训练和时延测量读到的都是 32×32 的蓝色裁剪图，而不是 64×32 的整张原图。
    for stage in ('training', 'latency'):
        uses = [item for item in seen if item[0] == stage and item[1] == FRAME]
        assert uses and all(item[2:] == ((32, 32), BLUE) for item in uses)
    assert all(item[2:] == ((48, 40), (20, 160, 60)) for item in seen if item[1] == LEAF)
    assert report['cpu_latency']['images'] > 0


def test_accepted_run_trains_reports_and_leaves_the_manifest_untouched(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    admit(root)
    before = {path.name: path.read_bytes() for path in dataset.iterdir()}
    monkeypatch.setattr(training, 'build_model', TinyNetwork)
    monkeypatch.setattr(inference, 'build_model', TinyNetwork)
    output = root / 'artifacts/experiments/disease_classification/maize/run-1'
    report = experiments.run(root / CONFIG, output, root=root, execute=True)
    assert before == {path.name: path.read_bytes() for path in dataset.iterdir()}
    run = read_json(output / 'run.json')
    assert run['status'] == 'complete' and run['admission']['admitted'] is True
    assert run['attempts'] == [
        {'attempt': 1, 'bundle': 'attempt-1', 'input_size': 64, 'batch_size': 2, 'accumulation_steps': 2,
         'outcome': 'trained'}]
    assert (output / 'attempt-1/weights.pt').is_file()
    experiments.verify_source_snapshot(output / 'source.zip', report['identity']['code_sha256'])
    assert sorted(zipfile.ZipFile(output / 'source.zip').namelist()) == sorted(experiments.CODE)
    metadata = read_json(output / 'attempt-1/metadata.json')
    assert metadata['development_only'] is True and metadata['labels'] == ['a', 'b']
    assert metadata['sampling']['sampler'] == 'capped-exposure' and 'per_source' in metadata['validation']
    assert 'per_image' not in metadata['validation']
    history = read_json(output / 'attempt-1/training.json')
    # 训练实际抽取的次数等于采样计划给出的类别预算，说明训练路径用的是曝光上限规则的权重。
    assert history[0]['train_draws_by_class'] == metadata['sampling']['exposure']['class_budget'] == {'a': 9, 'b': 8}
    # 报告按类别列出计划次数、实际次数、占比和短缺。
    for label, planned in (('a', 9), ('b', 8)):
        draws = report['class_draws'][label]
        assert draws['planned_draws_per_epoch'] == draws['budget_draws_per_epoch'] == planned
        assert draws['drawn_per_epoch'] == [planned] and draws['actual_share'] == pytest.approx(planned / 17)
        assert draws['shortfall_per_epoch'] == draws['shortfall_actual_per_epoch'] == 0
    assert report['development_set']['images'] == 12 and report['development_set']['classes'] == 2
    assert report['independent_groups_per_class']['train'] == {'a': 10, 'b': 5}
    assert report['development_set']['independent_groups_by_source']['pretoria-field'] == 1  # Pretoria 属于同一个组
    assert report['development_set']['per_source']['pretoria-field'] == {
        'images': 4, 'independent_groups': 1,
        'macro_f1': pytest.approx(report['development_set']['per_source']['pretoria-field']['macro_f1']),
        'accuracy': report['development_set']['per_source']['pretoria-field']['accuracy']}
    # 开发集里未经盲审的室内照片和被隔离的图片与通过审核的田间照片分开报告，合计等于全部开发行。
    subsets = report['development_set']['subsets']
    assert subsets['all_development_rows']['images'] == 12
    assert subsets['reviewed_field_photos']['images'] == 4 and subsets['unreviewed_or_held']['images'] == 8
    assert subsets['all_development_rows']['macro_f1'] == pytest.approx(report['development_set']['macro_f1'])
    assert 0 <= subsets['reviewed_field_photos']['macro_f1'] <= 1
    predictions = read_json(output / 'development-predictions.json')
    assert len(predictions['rows']) == 12 and {row['sample_id'] for row in predictions['rows']} == {
        row['sample_id'] for row in rows_of(dataset) if row['usage'] == 'dev'}
    assert all(len(row['probabilities']) == 2 for row in predictions['rows'])
    assert report['focus_class_recall']['label'] == 'a' and 0 <= report['focus_class_recall']['recall'] <= 1
    assert report['worst_class_recall']['recall'] <= report['focus_class_recall']['recall']
    assert report['plantvillage']['present'] and report['plantvillage']['images'] == 7
    assert report['cpu_latency']['device'] == 'cpu' and report['cpu_latency']['threads'] == 2
    assert 0 < report['cpu_latency']['p50_ms'] <= report['cpu_latency']['p95_ms']
    assert report['selection'] == {'split': 'dev', 'metric': 'macro_f1',
                                   'score': metadata['validation']['macro_f1'], 'best_epoch': 1}
    assert report['training']['optimizer_updates'] == metadata['validation']['optimizer_updates'] == 5
    assert report['resolution'] == {'configured_input_size': 64, 'trained_input_size': 64, 'fell_back': False,
                                    'lower_resolution_attempts': [], 'comparable_at_configured_resolution': True}
    assert report['identity']['dataset_identity'] == 'd' * 64
    saved = read_json(output / 'report.json')
    assert saved == report and 'development_predictions' not in saved
    assert json.dumps(report, allow_nan=False)


def test_out_of_memory_moves_to_a_smaller_microbatch_then_a_lower_resolution(tmp_path, monkeypatch):
    root, _ = build_root(tmp_path)
    config = read_json(root / CONFIG)
    config['train'].update(input_size=224, batch_size=4, accumulation_steps=2)
    config['train']['fallbacks'] = [
        {'input_size': 224, 'batch_size': 2, 'accumulation_steps': 4},
        {'input_size': 192, 'batch_size': 4, 'accumulation_steps': 2}]
    write_json(root / CONFIG, config)
    admit(root)
    seen = []

    def train(args):
        seen.append((args.input_size, args.batch_size, args.accumulation_steps, args.output.name))
        if args.input_size > 192 or (args.input_size == 224 and args.batch_size > 2):
            raise torch.cuda.OutOfMemoryError('CUDA out of memory')
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / 'training.json').write_text('[{"optimizer_updates": 7}]', encoding='utf-8')
        (args.output / 'validation-predictions.json').write_text('{"epoch": 1}', encoding='utf-8')
        return {'validation': {'optimizer_updates': 7}}

    monkeypatch.setattr(training, 'train', train)
    monkeypatch.setattr(experiments, 'measure_latency', lambda *_args: {'p50_ms': 1., 'p95_ms': 2.})
    monkeypatch.setattr(experiments, 'build_report', lambda _metadata, _history, _rows, _labels, _config, _identity, **keywords: keywords)
    report = experiments.run(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-1', root=root, execute=True)
    assert seen == [(224, 4, 2, 'attempt-1'), (224, 2, 4, 'attempt-2'), (192, 4, 2, 'attempt-3')]
    assert [item['outcome'] for item in report['attempts']] == ['out_of_memory', 'out_of_memory', 'trained']
    assert read_json(root / 'artifacts/experiments/disease_classification/maize/run-1/attempt-1/attempt.json')['outcome'] == 'out_of_memory'


def test_a_run_that_fell_back_to_a_lower_resolution_is_listed_separately(tmp_path, monkeypatch):
    root, dataset = build_root(tmp_path)
    config = read_json(root / CONFIG)
    config['train'].update(input_size=96, fallbacks=[{'input_size': 64, 'batch_size': 2, 'accumulation_steps': 2}])
    write_json(root / CONFIG, config)
    admit(root)
    monkeypatch.setattr(training, 'build_model', TinyNetwork)
    monkeypatch.setattr(inference, 'build_model', TinyNetwork)
    real_train, failures = training.train, []

    def out_of_memory_once(args):
        if not failures:
            failures.append(args.input_size)
            raise torch.cuda.OutOfMemoryError('CUDA out of memory')
        return real_train(args)

    monkeypatch.setattr(training, 'train', out_of_memory_once)
    report = experiments.run(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-1', root=root, execute=True)
    assert failures == [96] and [item['outcome'] for item in report['training']['attempts']] == ['out_of_memory', 'trained']
    # 退到更低分辨率的结果在报告里单独列出，不当作配置分辨率的对照。
    assert report['resolution'] == {'configured_input_size': 96, 'trained_input_size': 64, 'fell_back': True,
                                    'lower_resolution_attempts': [64], 'comparable_at_configured_resolution': False}
    assert report['training']['input_size'] == 64 and report['training']['configured_input_size'] == 96
    baseline = {**report, 'experiment': 'baseline', 'training': {**report['training'], 'input_size': 96}}
    compared = experiments.compare_with_baseline(report, baseline)
    assert compared['trained_input_sizes'] == {'baseline': 96, 'candidate': 64}
    assert compared['configured_resolution_comparison'] is False and '不是配置分辨率的对照' in compared['scope']
    # 双方都在配置的分辨率上训练时，才是配置分辨率上的对照。
    at_config = experiments.compare_with_baseline(baseline, baseline)
    assert at_config['configured_resolution_comparison'] is True


@pytest.mark.parametrize('fallbacks, match', [
    ([{'rate': 1}], '只能包含'),
    ([{'input_size': 32, 'batch_size': 2, 'accumulation_steps': 2}], '不小于 64'),
    ([{'input_size': 192, 'batch_size': 2, 'accumulation_steps': 1}], '有效批量不变'),
    ([{'input_size': 256, 'batch_size': 2, 'accumulation_steps': 2}], '先在同一分辨率减小微批'),
    ([{'batch_size': 2, 'accumulation_steps': 2}], '先在同一分辨率减小微批'),
])
def test_fallbacks_must_keep_the_effective_batch_and_reduce_memory(tmp_path, fallbacks, match):
    root, _ = build_root(tmp_path)
    config = read_json(root / CONFIG)
    config['train']['fallbacks'] = fallbacks
    write_json(root / CONFIG, config)
    with pytest.raises(ValueError, match=match):
        experiments.load_config(root / CONFIG, root=root)


def test_pending_decisions_and_output_root_are_validated(tmp_path):
    root, _ = build_root(tmp_path)
    config = read_json(root / CONFIG)
    write_json(root / CONFIG, {**config, 'pending_decisions': ''})
    with pytest.raises(ValueError, match='pending_decisions'):
        experiments.load_config(root / CONFIG, root=root)
    write_json(root / CONFIG, {**config, 'output_root': 'artifacts/experiments/'})
    with pytest.raises(ValueError, match='output_root 须是'):
        experiments.load_config(root / CONFIG, root=root)


def test_baseline_comparison_reports_regressions_in_both_directions():
    def report(macro, rust, village, p95):
        return {'experiment': 'candidate', 'identity': {'dataset_identity': 'd', 'content_sha256': {}},
                'development_set': {'macro_f1': macro, 'per_class': {'a': {}, 'b': {}}},
                'focus_class_recall': {'recall': rust}, 'worst_class_recall': {'recall': rust},
                'plantvillage': {'present': village, 'macro_f1': macro},
                'cpu_latency': None if p95 is None else {'p95_ms': p95},
                'training': {'input_size': 224, 'configured_input_size': 224}}

    baseline = {**report(.9, .8, True, 10.), 'experiment': 'baseline'}
    compared = experiments.compare_with_baseline(report(.91, .7, True, 12.), baseline)
    assert compared['difference'] == {'development_macro_f1': pytest.approx(.01), 'focus_class_recall': pytest.approx(-.1),
                                      'worst_class_recall': pytest.approx(-.1), 'plantvillage_macro_f1': pytest.approx(.01),
                                      'cpu_p95_ms': pytest.approx(2.)}
    # 质量指标下降是回退；CPU 时延从 10 秒增加到 12 秒也是回退。
    assert compared['regressed'] == {'development_macro_f1': False, 'focus_class_recall': True,
                                     'worst_class_recall': True, 'plantvillage_macro_f1': False, 'cpu_p95_ms': True}
    compared = experiments.compare_with_baseline(report(.95, .9, True, 8.), baseline)
    assert not any(compared['regressed'].values())
    compared = experiments.compare_with_baseline(report(.9, .8, False, None), baseline)
    assert 'plantvillage_macro_f1' not in compared['difference'] and 'cpu_p95_ms' not in compared['difference']
    with pytest.raises(ValueError, match='不能比较'):
        experiments.compare_with_baseline({**report(.9, .8, True, None), 'identity': {'dataset_identity': 'e', 'content_sha256': {}}}, baseline)


def test_loaded_module_outside_the_root_is_refused(tmp_path, monkeypatch):
    root, _ = build_root(tmp_path)
    admit(root)
    # 本进程加载的模块来自真实仓库，不是临时仓库里的那份副本：只核对副本的哈希不能放行。
    monkeypatch.setattr(experiments, 'executed_sources', REAL_EXECUTED_SOURCES)
    with pytest.raises(experiments.ExperimentRejected, match='已加载的模块与实验使用的根目录不一致.*sampling.py'):
        experiments.source_hashes(root)
    assert set(experiments.source_hashes(experiments.ROOT)) == set(experiments.CODE)
    # 某个模块被从别处加载（例如另一份检出或 site-packages）时同样拒绝。
    loaded = REAL_EXECUTED_SOURCES()
    monkeypatch.setattr(experiments, 'executed_sources', lambda: {**loaded, 'ml/agrivision_ml/train.py': tmp_path / 'train.py'})
    with pytest.raises(experiments.ExperimentRejected, match='已加载的模块与实验使用的根目录不一致.*train.py'):
        experiments.source_hashes(experiments.ROOT)
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch,
            '已加载的模块与实验使用的根目录不一致')


def test_source_snapshot_is_checked_against_the_execution_identity(tmp_path, monkeypatch):
    root, _ = build_root(tmp_path)
    code = experiments.source_hashes(root)
    snapshot = root / 'source.zip'
    experiments.write_source_snapshot(snapshot, root, code)
    experiments.verify_source_snapshot(snapshot, code)
    with pytest.raises(FileExistsError):
        experiments.write_source_snapshot(snapshot, root, code)  # 不覆盖已有的快照
    # 快照里一个文件的内容与执行身份不同：拒绝。
    with zipfile.ZipFile(snapshot) as archive, zipfile.ZipFile(root / 'other.zip', 'w') as tampered:
        for name in archive.namelist():
            content = archive.read(name)
            tampered.writestr(name, content + b'\n# edited\n' if name == 'ml/agrivision_ml/sampling.py' else content)
    with pytest.raises(experiments.ExperimentRejected, match='源码快照与执行身份记录的哈希不一致：ml/agrivision_ml/sampling.py'):
        experiments.verify_source_snapshot(root / 'other.zip', code)
    with zipfile.ZipFile(root / 'missing.zip', 'w') as archive:
        archive.write(root / 'ml/agrivision_ml/train.py', 'ml/agrivision_ml/train.py')
    with pytest.raises(experiments.ExperimentRejected, match='文件清单与执行身份不一致'):
        experiments.verify_source_snapshot(root / 'missing.zip', code)


def flatten(value, prefix=()):
    """把嵌套的配置摊平成路径到值的映射，便于逐项比较。"""
    if isinstance(value, dict):
        return {path: item for key, part in value.items() for path, item in flatten(part, (*prefix, key)).items()}
    if isinstance(value, list):
        return {path: item for index, part in enumerate(value) for path, item in flatten(part, (*prefix, index)).items()}
    return {prefix: value}


def test_c0_and_e1_differ_only_in_resolution_settings():
    configs = experiments.ROOT / 'configs/experiments'
    c0 = read_json(configs / 'maize-c0-clean-baseline.json')
    e1 = read_json(configs / 'maize-e1-resolution.json')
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
        assert config['dataset']['path'] == 'data/datasets/disease/maize/v20261222-04'
        assert config['train']['train_loss'] == 'ce' and config['train']['architecture'] == 'convnext_tiny'
        # 四个类别目标相同：单图每轮最多 2 次，类别内的组上限 54；C0 和 E1 的设置完全一致。
        assert config['sampling']['exposure'] == {'power': 0.5, 'max_ratio': 4,
                                                  'max_image_draws_per_epoch': 2, 'max_group_draws_per_epoch': 54}
        # 训练轮数与早停耐心值注明为待决策者确认，数值未改动。
        assert (config['train']['epochs'], config['train']['patience']) == (4, 5)
        assert any('epochs=4' in item and 'patience=5' in item and '待决策者确认' in item for item in config['pending_decisions'])
    assert c0['sampling'] == e1['sampling'] and c0['pending_decisions'] == e1['pending_decisions']


def test_command_line_entry(tmp_path, capsys):
    root, _ = build_root(tmp_path)
    output = root / 'artifacts/experiments/disease_classification/maize/run-1'
    arguments = ['--config', str(root / CONFIG), '--output', str(output)]
    experiments.main(arguments, root=root)
    plan = json.loads(capsys.readouterr().out)
    assert plan['experiment'] == 'maize-c0-clean-baseline' and plan['admission']['admitted'] is False
    assert set(plan['class_draws']) == {'a', 'b'} and not output.exists()
    output.mkdir(parents=True)
    experiments.main(arguments, root=root)
    assert '实验目录已存在' in json.loads(capsys.readouterr().out)['output']['problem']
    admit(root)
    with pytest.raises(SystemExit, match='拒绝运行：.*实验目录已存在'):
        experiments.main([*arguments, '--execute'], root=root)


# ---------------------------------------------------------------- 子进程里的真实命令行
SCRIPT = r'''
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
root = Path(sys.argv[1])
mode = sys.argv[2]
config = root / sys.argv[3] if len(sys.argv) > 3 else root
output = root / "artifacts/experiments/disease_classification/maize" / (sys.argv[4] if len(sys.argv) > 4 else "cli-run")
from ml.agrivision_ml import controlled_experiment as experiments, dataset_admission as admissions
from ml.agrivision_ml import inference, train as training
if mode == "import-check":
    args = training.parser().parse_args(["--data-root", str(root), "--manifest", str(root / "m.csv"), "--labels", str(root / "l.json"),
                                         "--output", str(root / "o"), "--no-pretrained"])
    training.distillation_inputs(args, [], ["a"])
    print("RESULT " + json.dumps({"distillation_loaded": "ml.agrivision_ml.distillation_data" in sys.modules,
                                  "root_matches": experiments.ROOT == root.resolve()}))
    raise SystemExit(0)
if mode == "train":
    class TinyNetwork(torch.nn.Module):
        def __init__(self, *args, **keywords):
            super().__init__()
            self.classifier = torch.nn.Linear(3, 2)
        def forward(self, images):
            return self.classifier(images.mean((2, 3)))
    import torch
    training.build_model = TinyNetwork
    inference.build_model = TinyNetwork
    mode = "execute"
if mode == "execute":
    experiments.main(["--config", str(config), "--output", str(output), "--execute"], root=root)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
elif mode == "preflight":
    report = experiments.run(config, output, root=root)
else:
    import contextlib, io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        admissions.main(sys.argv[3:], root=root)
    print("RESULT " + buffer.getvalue().strip())
    raise SystemExit(0)
print("RESULT " + json.dumps(report, ensure_ascii=False))
'''


def command_line(root, mode, *arguments):
    """在新的解释器里从临时仓库加载模块并运行真实的命令行入口。"""
    script = root / 'command_line.py'
    script.write_text('import torch\n' + SCRIPT, encoding='utf-8')
    environment = {**os.environ, 'PYTHONPATH': str(root), 'AGRIVISION_REVIEWER_IDS': REVIEWER, 'PYTHONIOENCODING': 'utf-8'}
    words = ['admission', mode, *arguments] if mode in ('export', 'sign') else [mode, *arguments]
    result = subprocess.run([sys.executable, str(script), str(root), *words], cwd=root, env=environment,
                            capture_output=True, text=True, encoding='utf-8', timeout=600)
    return result


def result_of(result):
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.split('RESULT ', 1)[1])


def test_real_command_line_from_frozen_manifest_to_signed_admission_and_execution(tmp_path):
    root, dataset = build_root(tmp_path)
    output = root / 'artifacts/experiments/disease_classification/maize/cli-run'
    config = str(root / CONFIG)
    # 共享训练器记录代码提交号，所以临时仓库是一个带一次空提交的 git 仓库（不改动任何全局配置）。
    for words in (['git', 'init', '-q'], ['git', 'add', '-A'], ['git', '-c', 'user.name=test', '-c',
                  'user.email=test@example.invalid', 'commit', '-q', '-m', 'test tree']):
        subprocess.run(words, cwd=root, check=True, capture_output=True)
    # 模块就是从临时仓库加载的，执行身份按这些已加载的文件计算。
    assert result_of(command_line(root, 'import-check')) == {'distillation_loaded': False, 'root_matches': True}
    # 1. 未签发：预检查给出各类别抽取次数和未获准的状态；执行被拒绝，没有新建目录。
    plan = result_of(command_line(root, 'preflight', config))
    assert plan['admission']['admitted'] is False and plan['class_draws']['a']['planned_draws_per_epoch'] == 9
    assert plan['identity']['uncommitted_sources'] == []  # 已提交的临时仓库没有未提交的源码
    refused = command_line(root, 'execute', config)
    assert refused.returncode != 0 and '拒绝运行：清单未获准训练' in refused.stderr + refused.stdout
    assert not output.exists()
    # 2. 导出、签发、追加准入记录；冻结记录没有变化。
    before = (dataset / FREEZE_RECORD).read_bytes()
    assert result_of(command_line(root, 'export', '--config', CONFIG, '--out', 'docs/local/export.json'))['kind'] == 'awaiting_signature'
    document = read_json(root / 'docs/local/export.json')
    write_json(root / 'docs/local/receipt.json', {'decision': 'approved', 'reviewer': REVIEWER,
                                                 'conditions_satisfied': True, 'identity': document['identity']})
    record = result_of(command_line(root, 'sign', '--export', 'docs/local/export.json', '--receipt', 'docs/local/receipt.json'))
    assert record['schema'] == admissions.RECORD_SCHEMA and (dataset / FREEZE_RECORD).read_bytes() == before
    assert result_of(command_line(root, 'preflight', config))['admission']['admitted'] is True
    # 3. 执行成功：报告、运行记录和源码快照齐全。
    report = result_of(command_line(root, 'train', config))
    assert read_json(output / 'run.json')['status'] == 'complete' and report['class_draws']['b']['drawn_per_epoch'] == [8]
    assert (output / 'development-predictions.json').is_file()
    assert sorted(zipfile.ZipFile(output / 'source.zip').namelist()) == sorted(experiments.CODE)
    # 4. 批准之后源码发生变化：旧批准失效，执行被拒绝；用旧的导出再签发也被拒绝。
    sampling = root / 'ml/agrivision_ml/sampling.py'
    sampling.write_text(sampling.read_text(encoding='utf-8') + '\n# changed after the signature\n', encoding='utf-8')
    plan = result_of(command_line(root, 'preflight', config))
    assert plan['admission']['admitted'] is False and '不覆盖本次运行的身份' in plan['admission']['reason']
    assert plan['identity']['uncommitted_sources'] == ['ml/agrivision_ml/sampling.py']
    refused = command_line(root, 'execute', config, 'cli-run-2')
    assert refused.returncode != 0 and '不覆盖本次运行的身份' in refused.stderr + refused.stdout
    assert not (output.parent / 'cli-run-2').exists()
    refused = command_line(root, 'sign', '--export', 'docs/local/export.json', '--receipt', 'docs/local/receipt.json')
    assert refused.returncode != 0 and '请重新导出后再签发' in refused.stderr + refused.stdout
    assert len((dataset / ADMISSION_RECORD).read_text(encoding='utf-8').splitlines()) == 1

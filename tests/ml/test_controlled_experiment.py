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
from ml.agrivision_ml.source_rights import LOCAL_ANALYSIS, TRAINING, DISTRIBUTION, DEPLOYMENT
from ml.agrivision_ml.source_rights import MAPPING_SCHEMA, SOURCE_MAPPING, digest
from admission_source_fixtures import bind_fixture_sources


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


def synthetic_development_audit(identifiers=('a0', 'b0'), *, labels=None, excluded=()):
    labels = labels or ['a', 'b']
    rows = [{'sample_id': sample, 'label': label, 'included': True, 'reasons': [],
             'sha256': hashlib.sha256(sample.encode()).hexdigest(), 'source': 'synthetic'}
            for sample, label in zip(identifiers, labels)]
    rows += [{'sample_id': sample, 'label': 'b', 'included': False, 'reasons': ['status_not_accepted']}
             for sample in excluded]
    binding = {'rows': rows, 'selected_sample_ids': sorted(identifiers), 'rights_identity': {'fixture': True}, 'missing_labels': []}
    return {**binding, 'denominator_sha256': digest(binding), 'original_rows': len(rows),
            'selected_rows': len(identifiers), 'excluded_rows': len(excluded), 'ok': True}


# 来源表 data/catalog/sources.jsonl 的使用权记录：四项用途都允许，适用范围只覆盖研究用途，证据字段齐全。
RIGHTS = 'docs/local/rights.md'
SOURCES = ('fieldplant-rf-v11', 'plantwild_v1', 'plantvillage-maize', 'pretoria-field')


def use(value='allowed', scope='research_only', **changes):
    """来源表里的一项使用权；changes 用于改写其中任何一个字段。"""
    return {'value': value, 'scope': scope, 'evidence_path': RIGHTS, 'clause_location': '许可第 1 条',
            'evidence_sha256': {RIGHTS: hashlib.sha256(b'usage evidence').hexdigest()},
            'rights_holder': '示例权利人', 'conditions': '仅用于研究', 'evidence_date': '2026-12-22', 'note': '', **changes}


def write_source_table(root, changes=None):
    """写出来源表。changes 按来源给出要改写的项：某一项用途换成给定的记录，或用 None 删掉它。"""
    (root / RIGHTS).parent.mkdir(parents=True, exist_ok=True)
    (root / RIGHTS).write_text('usage evidence', encoding='utf-8')
    (root / 'data/catalog').mkdir(parents=True, exist_ok=True)
    rows = []
    for source in SOURCES:
        uses = {name: use() for name in (LOCAL_ANALYSIS, TRAINING, DISTRIBUTION, DEPLOYMENT)}
        for name, item in (changes or {}).get(source, {}).items():
            if item is None:
                del uses[name]
            else:
                uses[name] = item
        rows.append({'dataset_id': source, 'license': 'CC0', 'rights_status': 'unknown', 'allowed_uses': uses})
    if (root / DATASET / 'manifest.jsonl').is_file():
        from ml.agrivision_ml.source_rights import original_sample

        samples = [original_sample({**row, 'source': row['source_version']}) for row in rows_of(root / DATASET)
                   if row['usage'] != 'reference']
        entries = bind_fixture_sources(root, rows, samples, {'path': RIGHTS, 'sha256': file_sha256(root / RIGHTS)})
        write_json(root / SOURCE_MAPPING, {'schema': MAPPING_SCHEMA, 'version': 'fixture-v1', 'entries': entries})
    (root / 'data/catalog/sources.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')


def read_source_table(root):
    return [json.loads(line) for line in (root / 'data/catalog/sources.jsonl').read_text(encoding='utf-8').splitlines()]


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
    write_source_table(root)
    images = root / 'images'
    images.mkdir()
    records = []
    archives = root / 'data'
    archives.mkdir(exist_ok=True)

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
                  'votes_oppose': 0, 'label_evidence_level': 'machine_blind_vote_proxy',
                  'review_ref': f'inputs/dev-reviews.jsonl#sample-{len(records)}',
                  'diagnostic': False, 'archive': 'data/photos.zip' if member else 'unknown',
                  'archive_sha256': file_sha256(root / 'data/photos.zip') if member else 'unknown',
                  'member': member or 'unknown', 'crop_box': crop_box or 'unknown',
                  'group_declared': 'declared-' + group, 'collection_group': 'unknown', 'rights_status': 'unknown'}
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
        add('a', f'pv-dev-{index}', 'dev', 'plantvillage-maize', status='accepted_proxy', reviewed=False)
    for index in range(3):  # Pretoria 的开发验证图片属于同一个组
        add('a', 'pretoria-dev-session', 'dev', 'pretoria-field', status='accepted_proxy')
    for index in range(4):
        add('b', f'pv-b-dev-{index}', 'dev', 'plantvillage-maize', status='accepted_proxy', reviewed=False)
    add('b', 'pretoria-dev-session', 'dev', 'pretoria-field', status='accepted_proxy')
    add('a', 'held-dev', 'dev', 'plantwild_v1', status='quarantine', member=HELD)
    records.append({'usage': 'reference', 'path': 'images/never-opened.png', 'sample_id': 'reference-1'})
    (root / 'inputs/dev-reviews.jsonl').write_text(''.join(json.dumps({
        **{key: row[key] for key in ('sample_id', 'sha256', 'label', 'votes_oppose', 'label_evidence_level')}, 'source': row['source_version'],
        'final_status': row['status'], 'source_files': {'review': {'path': RIGHTS, 'sha256': file_sha256(root / RIGHTS)}}
    }) + '\n' for row in records if row['usage'] == 'dev'), encoding='utf-8')
    config = read_json(experiments.ROOT / CONFIG)
    # 临时配置默认按研究线运行；发布候选线由个别测试显式指定。
    config.update(label_file='configs/labels/synthetic.json', labels=['a', 'b'], data_root='.', line='research')
    config['pretrained'] = {**config['pretrained'], 'path': 'weights.pth', 'sha256': file_sha256(weights)}
    config['train'].update(input_size=64, batch_size=2, accumulation_steps=2, device='cpu', epochs=1)
    config['report']['recall_label'] = 'a'
    write_json(root / CONFIG, config)
    write_json(root / E1, {**read_json(experiments.ROOT / E1), 'label_file': 'configs/labels/synthetic.json',
                           'labels': ['a', 'b'], 'data_root': '.', 'line': 'research', 'pretrained': config['pretrained'],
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
    write_source_table(root)
    return root, dataset


def admit(root, configs=(CONFIG,), *, decision='approved', reviewer=REVIEWER, identity=None, line=None):
    """正式准入：导出待签发身份，审核者签发，追加准入记录。测试使用专用的审核者身份。"""
    exported, receipt = root / 'docs/local/export.json', root / 'docs/local/receipt.json'
    document = admissions.export([root / name for name in configs], root=root, line=line)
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


def test_sign_refuses_an_export_whose_dataset_path_was_rewritten(tmp_path):
    root, dataset = build_root(tmp_path)
    exported, receipt = root / 'docs/local/export.json', root / 'docs/local/receipt.json'
    document = admissions.export([root / CONFIG], root=root)
    write_json(receipt, {'decision': 'approved', 'reviewer': REVIEWER, 'conditions_satisfied': True,
                         'identity': document['identity']})
    # 导出文件里的清单路径被改成另一个目录。路径不在签发身份里，身份核对仍会通过，签发必须被拒绝。
    other = root / 'data/datasets/disease/maize/another-version'
    shutil.copytree(dataset, other)
    altered = json.loads(json.dumps(document))
    altered['dataset']['path'] = 'data/datasets/disease/maize/another-version'
    write_json(exported, altered)
    with pytest.raises(admissions.AdmissionRefused, match='清单路径与实际核对过的清单目录不一致'):
        admissions.sign(exported, receipt, root=root)
    assert not list(root.rglob(ADMISSION_RECORD))  # 任何目录都没有被写入
    # 没有被改写的导出文件可以签发，记录写进实际核对过的那个清单目录。
    write_json(exported, document)
    admissions.sign(exported, receipt, root=root)
    assert [path.parent for path in root.rglob(ADMISSION_RECORD)] == [dataset]


@pytest.mark.parametrize('change', ['config', 'weights', 'manifest'])
def test_admission_is_bound_to_the_config_weights_and_manifest_content(tmp_path, monkeypatch, change):
    root, dataset = build_root(tmp_path)
    admit(root)
    if change == 'config':
        config = read_json(root / CONFIG)
        config['train']['seed'] = 43
        write_json(root / CONFIG, config)
    elif change == 'weights':
        # 权重文件和配置里记录的哈希一起更换，初始化权重的核对才能通过，拒绝只能来自准入记录。
        (root / 'weights.pth').write_bytes(b'replaced')
        config = read_json(root / CONFIG)
        config['pretrained']['sha256'] = file_sha256(root / 'weights.pth')
        write_json(root / CONFIG, config)
        refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '不覆盖本次运行的身份')
        # 重新签发后可以运行；再把准入记录里记下的权重哈希改成别的值，记录仍然是一份自洽的批准，
        # 但不再覆盖本次运行，说明准入记录确实绑定了初始化权重。
        admit(root)
        assert plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')['admission']['admitted'] is True
        lines = (dataset / ADMISSION_RECORD).read_text(encoding='utf-8').splitlines()
        record = json.loads(lines[-1])
        for place in (record['export']['experiments'], record['export']['identity']['experiments']):
            place[0]['inputs']['pretrained']['sha256'] = '0' * 64
        record['approval']['identity'] = record['export']['identity']
        (dataset / ADMISSION_RECORD).write_text('\n'.join([*lines[:-1], json.dumps(record)]) + '\n', encoding='utf-8')
        refused(root, root / 'artifacts/experiments/disease_classification/maize/run-2', monkeypatch, '不覆盖本次运行的身份')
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
    assert (plan['train_images'], plan['development_images']) == (17, 11)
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
    assert plan['classes'] == 2 and plan['train_images'] == 17 and plan['development_images'] == 11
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
    # 研究线的产物在模型包和报告里都标注仅限研究用途。
    assert metadata['admission_line'] == 'research' and metadata['usage_restriction'] == '仅限研究用途，不得发布'
    assert report['identity']['admission_line'] == 'research' and report['identity']['usage_restriction'] == '仅限研究用途，不得发布'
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
    assert report['development_set']['images'] == 11 and report['development_set']['classes'] == 2
    assert report['conservative_groups_per_class']['train'] == {'a': 10, 'b': 5}
    assert report['development_set']['conservative_groups_by_source']['pretoria-field'] == 1
    assert report['development_set']['per_source']['pretoria-field'] == {
        'images': 4, 'conservative_groups': 1, 'independent_capture_groups': None,
        'macro_f1': pytest.approx(report['development_set']['per_source']['pretoria-field']['macro_f1']),
        'accuracy': report['development_set']['per_source']['pretoria-field']['accuracy']}
    # 仅对合格开发行分片；原始隔离行只在分母审核与排除原因中报告。
    subsets = report['development_set']['subsets']
    assert subsets['all_qualified_development_rows']['images'] == 11
    assert subsets['blind_reviewed_qualified_rows']['images'] == 4 and subsets['other_qualified_rows']['images'] == 7
    assert subsets['all_qualified_development_rows']['macro_f1'] == pytest.approx(report['development_set']['macro_f1'])
    assert 0 <= subsets['blind_reviewed_qualified_rows']['macro_f1'] <= 1
    predictions = read_json(output / 'development-predictions.json')
    assert len(predictions['rows']) == 11 and {row['sample_id'] for row in predictions['rows']} == {
        row['sample_id'] for row in rows_of(dataset) if row['usage'] == 'dev' and row['status'] != 'quarantine'}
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
                                    'lower_resolution_attempts': [], 'out_of_memory_attempts': [],
                                    'comparable_at_configured_resolution': True}
    assert report['identity']['dataset_identity'] == 'd' * 64
    saved = read_json(output / 'report.json')
    assert saved == report and 'development_predictions' not in saved
    assert json.dumps(report, allow_nan=False)


def test_out_of_memory_keeps_microbatch_option_but_stops_before_lower_resolution(tmp_path, monkeypatch):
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
        (args.output / 'metadata.json').write_text('{}', encoding='utf-8')
        return {'validation': {'optimizer_updates': 7}}

    monkeypatch.setattr(training, 'train', train)
    monkeypatch.setattr(experiments, 'measure_latency', lambda *_args: {'p50_ms': 1., 'p95_ms': 2.})
    monkeypatch.setattr(experiments, 'build_report', lambda _metadata, _history, _rows, _labels, _config, _identity, **keywords: keywords)
    output = root / 'artifacts/experiments/disease_classification/maize/run-1'
    with pytest.raises(experiments.ExperimentRejected, match='A100'):
        experiments.run(root / CONFIG, output, root=root, execute=True)
    assert seen == [(224, 4, 2, 'attempt-1'), (224, 2, 4, 'attempt-2')]
    card = read_json(output / 'a100-compute-request.json')
    assert not card['rental_authorized'] and card['owner_approval_required']
    assert [item['outcome'] for item in card['failed_attempts']] == ['out_of_memory', 'out_of_memory']
    assert read_json(root / 'artifacts/experiments/disease_classification/maize/run-1/attempt-1/attempt.json')['outcome'] == 'out_of_memory'


def test_historical_lower_resolution_reports_remain_descriptive():
    attempts = [{'input_size': 96, 'batch_size': 2, 'accumulation_steps': 2, 'outcome': 'out_of_memory'},
                {'input_size': 64, 'batch_size': 2, 'accumulation_steps': 2, 'outcome': 'trained'}]
    result = experiments.resolution_results(attempts, 96)
    assert result['fell_back'] and result['lower_resolution_attempts'] == [64]
    report = synthetic_scoped_comparison_report()
    report['training'] = {'input_size': 64, 'configured_input_size': 96}
    baseline = {**report, 'training': {'input_size': 96, 'configured_input_size': 96}}
    compared = experiments.compare_with_baseline(report, baseline)
    assert not compared['configured_resolution_comparison']
    assert '不是配置分辨率的对照' in compared['scope']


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


def test_decisions_output_root_and_line_are_validated(tmp_path):
    root, _ = build_root(tmp_path)
    config = read_json(root / CONFIG)
    write_json(root / CONFIG, {**config, 'decisions': ''})
    with pytest.raises(ValueError, match='decisions'):
        experiments.load_config(root / CONFIG, root=root)
    # 准入线必须声明：配置里缺少 line，或写了两种以外的值，都不能运行。
    for line in ('missing', 'production', 'Research'):
        write_json(root / CONFIG, {key: value for key, value in {**config, 'line': line}.items() if line != 'missing'})
        with pytest.raises(ValueError, match='必须且只能包含这些字段' if line == 'missing' else 'line 须声明'):
            experiments.load_config(root / CONFIG, root=root)
    write_json(root / CONFIG, {**config, 'pretrained': {**config['pretrained'], 'origin': 'somewhere'}})
    with pytest.raises(ValueError, match='pretrained 须写明'):
        experiments.load_config(root / CONFIG, root=root)
    write_json(root / CONFIG, {**config, 'output_root': 'artifacts/experiments/'})
    with pytest.raises(ValueError, match='output_root 须是'):
        experiments.load_config(root / CONFIG, root=root)


def test_baseline_comparison_reports_regressions_in_both_directions():
    def report(macro, rust, village, p95):
        audit = synthetic_development_audit()
        subset_binding = {'development_denominator_sha256': audit['denominator_sha256'], 'sources': ['synthetic'],
                          'rows': [{'sample_id': row['sample_id'], 'label': row['label'], 'source': row['source']}
                                   for row in audit['rows']]}
        return {'experiment': 'candidate', 'identity': {'dataset_identity': 'd', 'content_sha256': {},
                                                        'development': audit},
                'development_set': {'images': 2, 'macro_f1': macro,
                                    'per_class': {'a': {'support': 1, 'recall': rust}, 'b': {'support': 1, 'recall': rust}}},
                'focus_class_recall': {'label': 'a', 'recall': rust, 'support': 1}, 'worst_class_recall': {'recall': rust},
                'plantvillage': {'present': village, 'macro_f1': macro, 'sources': ['synthetic'], 'images': 2,
                                'selected_sample_ids': ['a0', 'b0'], 'class_denominators': {'a': 1, 'b': 1},
                                'denominator_sha256': digest(subset_binding)},
                'cpu_latency': None if p95 is None else {'p95_ms': p95},
                'training': {'input_size': 224, 'configured_input_size': 224}}

    baseline = {**report(.9, .8, True, 10.), 'experiment': 'baseline'}
    compared = experiments.compare_with_baseline(report(.91, .7, True, 12.), baseline)
    assert compared['difference'] == {'development_macro_f1': pytest.approx(.01), 'focus_class_recall': pytest.approx(-.1),
                                      'worst_class_recall': pytest.approx(-.1), 'plantvillage_macro_f1': pytest.approx(.01),
                                      'cpu_p95_ms': pytest.approx(2.)}
    # 质量指标下降仍回退；性能变慢保留方向及差值，不构成质量否决。
    assert compared['regressed'] == {'development_macro_f1': False, 'focus_class_recall': True,
                                     'worst_class_recall': True, 'plantvillage_macro_f1': False, 'cpu_p95_ms': False}
    assert compared['performance_changes']['cpu_p95_ms']['direction'] == 'slower'
    compared = experiments.compare_with_baseline(report(.95, .9, True, 8.), baseline)
    assert not any(compared['regressed'].values())
    compared = experiments.compare_with_baseline(report(.9, .8, False, None), baseline)
    assert 'plantvillage_macro_f1' not in compared['difference'] and 'cpu_p95_ms' not in compared['difference']
    incompatible = experiments.compare_with_baseline({**report(.9, .8, True, None),
                                                       'identity': {'dataset_identity': 'e', 'content_sha256': {}}}, baseline)
    assert incompatible['comparable'] is False and '不能比较' in incompatible['reason']
    assert 'difference' not in incompatible and 'regressed' not in incompatible


def synthetic_scoped_comparison_report(*, focus='a', source='A', prefix='diagnostic'):
    audit = synthetic_development_audit()
    audit['rows'][0]['source'], audit['rows'][1]['source'] = 'A', 'B'
    audit['denominator_sha256'] = digest({key: audit[key] for key in (
        'rows', 'selected_sample_ids', 'rights_identity', 'missing_labels')})
    sample, label, score = ('a0', 'a', 0.) if source == 'A' else ('b0', 'b', 1.)
    subset_binding = {'development_denominator_sha256': audit['denominator_sha256'], 'sources': [source],
                      'rows': [{'sample_id': sample, 'label': label, 'source': source}]}
    return {'experiment': 'fixture', 'identity': {'dataset_identity': 'same', 'content_sha256': {}, 'development': audit},
            'development_set': {'images': 2, 'macro_f1': .5,
                                'per_class': {'a': {'support': 1, 'recall': 0.}, 'b': {'support': 1, 'recall': 1.}}},
            'focus_class_recall': {'label': focus, 'recall': 0. if focus == 'a' else 1., 'support': 1},
            'worst_class_recall': {'label': 'a', 'recall': 0., 'support': 1},
            'plantvillage': {'present': True, 'source_prefix': prefix, 'sources': [source], 'macro_f1': score,
                            'images': 1, 'selected_sample_ids': [sample], 'denominator_sha256': digest(subset_binding),
                            'class_denominators': {'a': int(label == 'a'), 'b': int(label == 'b')}},
            'cpu_latency': None, 'training': {'input_size': 224, 'configured_input_size': 224}}


def test_baseline_comparison_keeps_matching_actual_metric_scopes_even_with_different_prefix_text():
    candidate = synthetic_scoped_comparison_report(prefix='different text, same actual subset')
    result = experiments.compare_with_baseline(candidate, synthetic_scoped_comparison_report())
    assert result['comparable'] is True and result['incomparable_metrics'] == {}
    assert result['difference'] == {'development_macro_f1': 0., 'worst_class_recall': 0.,
                                    'focus_class_recall': 0., 'plantvillage_macro_f1': 0.}
    assert not any(result['regressed'].values())


@pytest.mark.parametrize('fault,omitted', [
    ('focus_label', 'focus_class_recall'), ('focus_missing_label', 'focus_class_recall'),
    ('focus_missing_support', 'focus_class_recall'), ('focus_support', 'focus_class_recall'),
    ('focus_recall', 'focus_class_recall'), ('focus_missing_class_recall', 'focus_class_recall'),
    ('source', 'plantvillage_macro_f1'), ('source_missing_sources', 'plantvillage_macro_f1'),
    ('source_missing_ids', 'plantvillage_macro_f1'), ('source_missing_hash', 'plantvillage_macro_f1'),
    ('source_missing_denominators', 'plantvillage_macro_f1'), ('source_hash', 'plantvillage_macro_f1'),
    ('source_ids', 'plantvillage_macro_f1'), ('source_denominators', 'plantvillage_macro_f1'),
    ('source_images', 'plantvillage_macro_f1'), ('source_present', 'plantvillage_macro_f1'),
])
def test_baseline_comparison_omits_only_metrics_with_changed_or_missing_local_scope(fault, omitted):
    baseline = synthetic_scoped_comparison_report()
    candidate = synthetic_scoped_comparison_report(focus='b' if fault == 'focus_label' else 'a',
                                                    source='B' if fault == 'source' else 'A')
    if fault.startswith('focus_missing_'):
        key = fault.removeprefix('focus_missing_')
        if key == 'class_recall':
            del candidate['development_set']['per_class']['a']['recall']
        else:
            del candidate['focus_class_recall'][key]
    elif fault == 'focus_support':
        candidate['focus_class_recall']['support'] = 2
    elif fault == 'focus_recall':
        candidate['focus_class_recall']['recall'] = 1.
    elif fault.startswith('source_missing_'):
        key = {'ids': 'selected_sample_ids', 'hash': 'denominator_sha256', 'denominators': 'class_denominators'}.get(
            fault.removeprefix('source_missing_'), fault.removeprefix('source_missing_'))
        del candidate['plantvillage'][key]
    elif fault == 'source_hash':
        candidate['plantvillage']['denominator_sha256'] = '0' * 64
    elif fault == 'source_ids':
        candidate['plantvillage']['selected_sample_ids'] = ['b0']
    elif fault == 'source_denominators':
        candidate['plantvillage']['class_denominators'] = {'a': 0, 'b': 1}
    elif fault == 'source_images':
        candidate['plantvillage']['images'] = 2
    elif fault == 'source_present':
        candidate['plantvillage']['present'] = False
    result = experiments.compare_with_baseline(candidate, baseline)
    assert result['comparable'] is True
    assert result['difference']['development_macro_f1'] == 0.
    assert result['difference']['worst_class_recall'] == 0.
    assert set(result['incomparable_metrics']) == {omitted} and result['incomparable_metrics'][omitted]
    assert omitted not in result['difference'] and omitted not in result['regressed']
    retained = 'plantvillage_macro_f1' if omitted == 'focus_class_recall' else 'focus_class_recall'
    assert result['difference'][retained] == 0. and result['regressed'][retained] is False


def test_baseline_comparison_keeps_overall_metric_when_both_local_scopes_change():
    result = experiments.compare_with_baseline(synthetic_scoped_comparison_report(focus='b', source='B'),
                                                synthetic_scoped_comparison_report())
    assert result['comparable'] is True
    assert result['difference'] == {'development_macro_f1': 0., 'worst_class_recall': 0.}
    assert set(result['incomparable_metrics']) == {'focus_class_recall', 'plantvillage_macro_f1'}
    assert set(result['regressed']) == set(result['difference'])


def test_baseline_comparison_does_not_fill_legacy_local_evidence_and_keeps_overall_delta():
    baseline, candidate = synthetic_scoped_comparison_report(), synthetic_scoped_comparison_report()
    for report in (baseline, candidate):
        report['focus_class_recall'] = {'recall': 0.}
        report['plantvillage'] = {'present': True, 'source_prefix': 'A', 'macro_f1': 0.}
    candidate['development_set']['macro_f1'] = .6
    result = experiments.compare_with_baseline(candidate, baseline)
    assert result['comparable'] is True
    assert result['difference']['development_macro_f1'] == pytest.approx(.1)
    assert result['regressed']['development_macro_f1'] is False
    assert set(result['difference']) == {'development_macro_f1', 'worst_class_recall'}
    assert set(result['incomparable_metrics']) == {'focus_class_recall', 'plantvillage_macro_f1'}


def test_baseline_comparison_requires_actual_row_sources_for_source_subset_evidence():
    baseline, candidate = synthetic_scoped_comparison_report(), synthetic_scoped_comparison_report()
    for report in (baseline, candidate):
        audit = report['identity']['development']
        del audit['rows'][0]['source']
        audit['denominator_sha256'] = digest({key: audit[key] for key in (
            'rows', 'selected_sample_ids', 'rights_identity', 'missing_labels')})
    result = experiments.compare_with_baseline(candidate, baseline)
    assert result['comparable'] is True
    assert set(result['difference']) == {'development_macro_f1', 'worst_class_recall', 'focus_class_recall'}
    assert '逐行来源证据' in result['incomparable_metrics']['plantvillage_macro_f1']


@pytest.mark.parametrize('fault', ['different_ids', 'legacy', 'hash', 'per_class', 'inconsistent_ids', 'invalid_qualification', 'audit_counts'])
def test_baseline_comparison_refuses_changed_qualified_denominators_without_differences(fault):
    import copy

    audit = synthetic_development_audit()
    baseline = {'experiment': 'baseline', 'identity': {'dataset_identity': 'd', 'content_sha256': {}, 'development': audit},
                'development_set': {'images': 2, 'per_class': {'a': {'support': 1}, 'b': {'support': 1}}}}
    candidate = copy.deepcopy(baseline)
    if fault == 'different_ids':
        candidate['identity']['development'] = synthetic_development_audit(('a1', 'b1'))
    elif fault == 'legacy':
        del candidate['identity']['development']
    elif fault == 'hash':
        candidate['identity']['development']['denominator_sha256'] = '0' * 64
    elif fault == 'per_class':
        candidate['development_set']['per_class']['a']['support'] = 2
    elif fault == 'inconsistent_ids':
        candidate['identity']['development']['selected_sample_ids'] = ['a1', 'b0']
    elif fault == 'invalid_qualification':
        candidate['identity']['development']['ok'] = False
    else:
        candidate['identity']['development']['selected_rows'] = 3
    result = experiments.compare_with_baseline(candidate, baseline)
    assert result['comparable'] is False and result['reason'].startswith('报告不可比较：')
    assert 'difference' not in result and 'regressed' not in result


def test_pure_synthetic_report_counts_only_qualified_rows_and_labels_conservative_groups():
    from ml.agrivision_ml.sampling import sampling_plan

    labels = ['a', 'b']
    train = [dict(sample_id=f't-{label}', path=f'{label}.jpg', label=label, group='train-near', source='fixture', split='train')
             for label in labels]
    development = [dict(sample_id=sample, path=f'{sample}.jpg', label=label, group='dev-near', source='fixture', split='val',
                        status='accepted_proxy', blind_reviewed=True) for sample, label in (('a0', 'a'), ('a1', 'a'), ('b0', 'b'))]
    audit = synthetic_development_audit(('a0', 'a1', 'b0'), labels=['a', 'a', 'b'], excluded=('held',))
    for row in audit['rows']:
        row['source'] = 'fixture'
    audit['denominator_sha256'] = digest({key: audit[key] for key in (
        'rows', 'selected_sample_ids', 'rights_identity', 'missing_labels')})
    config = read_json(experiments.ROOT / CONFIG)
    config['train']['input_size'] = 64
    config['report']['recall_label'] = 'a'
    config['report']['source_prefix'] = 'fixture'
    _, sampling = sampling_plan(train, labels, 'class-group', 0, exposure=config['sampling']['exposure'])
    metrics = training.metrics(experiments.np.array([[2, 0], [0, 1]]))
    metadata = {'sampling': sampling, 'validation': {**metrics, 'epoch': 1,
                 'per_source': {'fixture': {**metrics, 'support': [2, 1]}}}}
    history = [{'train_draws_by_class': {'a': 1, 'b': 1}, 'optimizer_updates': 1}]
    attempts = [{'input_size': 64, 'batch_size': 1, 'accumulation_steps': 1, 'outcome': 'trained'}]
    predictions = {'labels': labels, 'rows': [{'sample_id': row['sample_id'], 'truth': labels.index(row['label']),
        'predicted': labels.index(row['label']), 'probabilities': [1., 0.] if row['label'] == 'a' else [0., 1.]}
        for row in development]}
    report = experiments.build_report(metadata, history, train + development, labels, config,
        {'dataset_identity': 'fixture', 'content_sha256': {}, 'development': audit}, attempts=attempts, predictions=predictions)
    assert report['group_counting'] == {'basis': 'group_near', 'kind': 'conservative_near_duplicate_groups',
                                        'independence_status': 'unverified', 'independent_capture_groups': None}
    summary = report['development_set']
    assert (summary['original_images'], summary['qualified_images'], summary['excluded_images']) == (4, 3, 1)
    assert summary['conservative_groups'] == 1 and summary['independent_capture_groups'] is None
    assert summary['exclusions'][0]['sample_id'] == 'held'
    assert summary['subsets']['all_qualified_development_rows']['images'] == 3
    assert report['independent_capture_groups_per_class'] == {'train': {'a': None, 'b': None}, 'dev': {'a': None, 'b': None}}
    assert 'independent_groups' not in summary and 'independent_groups_per_class' not in report
    assert report['plantvillage']['sources'] == ['fixture']
    assert report['plantvillage']['selected_sample_ids'] == ['a0', 'a1', 'b0']
    assert report['plantvillage']['class_denominators'] == {'a': 2, 'b': 1}
    assert report['plantvillage']['denominator_sha256']
    assert experiments.compare_with_baseline(report, report)['incomparable_metrics'] == {}


@pytest.mark.parametrize('has_root', [False, True])
def test_frozen_original_metadata_requires_explicit_provenance_root_and_preserves_literal_path(tmp_path, has_root):
    root, dataset = build_root(tmp_path)
    rows = rows_of(dataset)
    row = next(item for item in rows if item['usage'] == 'train' and item['path'].startswith('images/'))
    row['source_path'] = Path(row['path']).name
    row['source_sha256'] = row['sha256']
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in rows), encoding='utf-8')
    provenance = read_json(dataset / 'provenance.json')
    if has_root:
        provenance['source_root'] = 'images'
    write_json(dataset / 'provenance.json', provenance)
    stamp(dataset)
    if not has_root:
        with pytest.raises(PermissionError, match='provenance.source_root'):
            experiments.inspect(root / CONFIG, root=root)
    else:
        checked = experiments.inspect(root / CONFIG, root=root)
        selected = next(item for item in checked['rows'] if item['sample_id'] == row['sample_id'])
        assert selected['source_path'] == Path(row['path']).name and selected['source_root'] == 'images'
        assert checked['plan']['source_rights']['ok'] is True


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


def test_training_support_is_reported_for_both_lines(tmp_path):
    root, _ = build_root(tmp_path)
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')
    assert plan['line'] == 'research' and plan['source_rights'] == {'ok': True, 'problems': []}
    support = plan['training_support']
    # 来源只允许研究用途：研究线下全部训练图片可用，发布候选线下没有一张可用；候选数量不考虑权利。
    expected = {'a': {'images': 12, 'groups': 10}, 'b': {'images': 5, 'groups': 5}}
    assert support['research'] == support['candidates_ignoring_rights'] == expected
    assert support['production_candidate'] == {'a': {'images': 0, 'groups': 0}, 'b': {'images': 0, 'groups': 0}}


@pytest.mark.parametrize('fault, reason', [
    ('no_field', '权利待核'), ('unknown', '权利待核'), ('pending_review', '权利待核'),
    ('research_only_pending', '权利待核'), ('evidence_incomplete', '权利待核'), ('scope_unknown', '权利待核'),
    ('not_allowed', '权利不允许'), ('contradictory', '来源表自相矛盾'), ('missing_source', '权利待核'),
    ('missing_table', '权利待核'), ('evidence_missing', '权利待核'),
])
def test_sources_without_usage_verified_rights_cannot_be_exported_signed_or_run(tmp_path, monkeypatch, fault, reason):
    root, dataset = build_root(tmp_path)
    source = 'pretoria-field'
    if fault == 'no_field':
        table = read_source_table(root)
        del next(row for row in table if row['dataset_id'] == source)['allowed_uses']
        (root / 'data/catalog/sources.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in table), encoding='utf-8')
    elif fault in ('unknown', 'pending_review', 'research_only_pending'):
        # 清单行上的 trainable 标记和 rights_status 都不能代替来源表里的证据：这些取值一律按未核实处理。
        write_source_table(root, {source: {TRAINING: None}})
        rows = rows_of(dataset)
        for row in rows:
            if row.get('source_version') == source:
                row['rights_status'] = fault
        (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
        stamp(dataset)
    elif fault == 'evidence_incomplete':
        write_source_table(root, {source: {TRAINING: use(rights_holder='')}})
    elif fault == 'scope_unknown':
        write_source_table(root, {source: {TRAINING: use(scope='unknown')}})
    elif fault == 'not_allowed':
        write_source_table(root, {source: {TRAINING: use('not_allowed')}})
    elif fault == 'contradictory':
        write_source_table(root, {source: {LOCAL_ANALYSIS: use('not_allowed')}})
    elif fault == 'missing_source':
        table = [row for row in read_source_table(root) if row['dataset_id'] != source]
        (root / 'data/catalog/sources.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in table), encoding='utf-8')
    elif fault == 'missing_table':
        (root / 'data/catalog/sources.jsonl').unlink()
    else:
        (root / RIGHTS).unlink()
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')
    assert plan['source_rights']['ok'] is False
    assert {item['reason'] for item in plan['source_rights']['problems']} == {reason}
    # 没有核实的来源只保留清单里的引用：预检查仍能给出候选数量，但两条线可用数量都不把它算进去。
    assert plan['training_support']['research']['a']['images'] < 12
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch,
            f'来源的使用权未核实，研究线不能用于训练：.*{reason}')
    with pytest.raises(admissions.AdmissionRefused, match=f'不能导出或签发训练准入：.*{reason}'):
        admissions.export([root / CONFIG], root=root)
    assert not list(root.rglob(ADMISSION_RECORD))


def test_research_and_production_candidate_lines_are_admitted_separately(tmp_path, monkeypatch):
    root, _ = build_root(tmp_path)
    output = root / 'artifacts/experiments/disease_classification/maize/run-1'
    # 发布候选线要求初始化权重带有许可证据文件；来源使用权见下文。
    write_json(root / CONFIG, {**read_json(root / CONFIG), 'pretrained': {
        **read_json(root / CONFIG)['pretrained'], 'license_evidence': RIGHTS}})
    # 来源只允许研究用途：研究线可以通过准入检查；同一来源在发布候选线下被拒绝。
    research = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')
    assert research['source_rights']['ok'] is True
    candidate = experiments.run(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-0',
                                root=root, line='production_candidate')
    assert candidate['line'] == 'production_candidate' and candidate['source_rights']['ok'] is False
    assert {item['reason'] for item in candidate['source_rights']['problems']} == {'权利不允许'}
    admit(root)
    assert plan_of(root, root / 'artifacts/experiments/disease_classification/maize/run-0')['admission']['admitted'] is True
    with pytest.raises(experiments.ExperimentRejected, match='发布候选线不能用于训练：.*权利不允许'):
        experiments.run(root / CONFIG, output, root=root, execute=True, line='production_candidate')
    # 覆盖生产的范围，并且分发和部署两项都允许并覆盖生产：发布候选线才能通过来源使用权的核对。
    production = {name: use(scope='production') for name in (TRAINING, DISTRIBUTION, DEPLOYMENT)}
    write_source_table(root, {source: production for source in SOURCES})
    # 预检查同时给出两条线的结果，不必为了比较分别运行。
    both = experiments.run(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-0', root=root)
    assert {name: value['ok'] for name, value in both['source_rights_by_line'].items()} == {
        'research': True, 'production_candidate': True}
    assert both['training_support']['production_candidate'] == both['training_support']['research']
    assert experiments.run(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-0',
                           root=root, line='production_candidate')['source_rights']['ok'] is True
    # 签发记录绑定声明的准入线：为研究线签发的记录不能用于发布候选线，即使来源使用权在两条线下都满足。
    changed = experiments.run(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-0',
                              root=root, line='production_candidate')
    assert changed['admission']['admitted'] is False and '不覆盖本次运行的身份' in changed['admission']['reason']
    admit(root, line='production_candidate')
    assert experiments.run(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/run-0',
                           root=root, line='production_candidate')['admission']['admitted'] is True
    # 只缺少分发一项时，发布候选线不放行。
    write_source_table(root, {SOURCES[0]: {**production, DISTRIBUTION: None}})
    monkeypatch.setattr(training, 'train', unexpected)
    with pytest.raises(experiments.ExperimentRejected, match='发布候选线不能用于训练：.*权利待核'):
        experiments.run(root / CONFIG, output, root=root, execute=True, line='production_candidate')
    assert not output.exists()


def test_production_candidate_line_refuses_research_line_weights(tmp_path):
    root, _ = build_root(tmp_path)
    production = {name: use(scope='production') for name in (TRAINING, DISTRIBUTION, DEPLOYMENT)}
    write_source_table(root, {source: production for source in SOURCES})
    output = root / 'artifacts/experiments/disease_classification/maize'
    config = read_json(root / CONFIG)
    assert config['pretrained']['origin'] == 'public_pretrained' and config['pretrained']['license_evidence'] is None
    # 研究线接受来源已声明、许可证据暂缺的初始化权重，但把许可状态如实记为未核实。
    research = plan_of(root, output / 'run-0')
    assert research['weights_provenance'] == {'origin': 'public_pretrained', 'license_evidence': None,
                                              'license_evidence_sha256': None, 'license_status': 'unverified',
                                              'refusal': None}
    assert research['identity']['inputs']['pretrained']['license_status'] == 'unverified'
    assert 'refusal' not in research['identity']['inputs']['pretrained']
    # 本次运行只用到初始化权重这一项上游产物：不读取教师模型、蒸馏特征或旧的任务权重。
    assert research['upstream'] == {'pretrained': research['weights_provenance'], 'teacher_models': 'none',
                                    'distillation_features': 'none', 'previous_task_weights': 'none'}

    def candidate():
        return experiments.run(root / CONFIG, output / 'run-0', root=root, line='production_candidate')

    # 预检查只记录不拒绝；拒绝发生在执行、导出和签发。
    assert '初始化权重带有许可证据文件' in candidate()['upstream']['pretrained']['refusal']
    with pytest.raises(experiments.ExperimentRejected, match='发布候选线要求初始化权重带有许可证据文件'):
        experiments.run(root / CONFIG, output / 'run-1', root=root, line='production_candidate', execute=True)
    with pytest.raises(admissions.AdmissionRefused, match='发布候选线要求初始化权重带有许可证据文件'):
        admissions.export([root / CONFIG], root=root, line='production_candidate')
    # 初始化权重来自研究线的产物：发布候选线拒绝。
    write_json(root / CONFIG, {**config, 'pretrained': {**config['pretrained'], 'origin': 'research_artifact',
                                                        'license_evidence': RIGHTS}})
    assert '初始化权重来自研究线的产物' in candidate()['upstream']['pretrained']['refusal']
    with pytest.raises(experiments.ExperimentRejected, match='初始化权重来自研究线的产物，不能用于发布候选线'):
        experiments.run(root / CONFIG, output / 'run-1', root=root, line='production_candidate', execute=True)
    # 来源不是研究线产物，并且带有许可证据文件：核对通过，证据文件的内容哈希绑在准入身份里。
    write_json(root / CONFIG, {**config, 'pretrained': {**config['pretrained'], 'license_evidence': RIGHTS}})
    recorded = candidate()
    weights = recorded['identity']['inputs']['pretrained']
    assert weights['license_status'] == 'evidence_recorded'
    assert weights['license_evidence_sha256'] == file_sha256(root / RIGHTS)
    assert recorded['source_rights']['ok'] is True and recorded['upstream']['pretrained']['refusal'] is None


@pytest.mark.parametrize('change', ['record', 'evidence'])
def test_changed_source_rights_invalidate_a_signed_admission(tmp_path, monkeypatch, change):
    root, _ = build_root(tmp_path)
    admit(root)
    output = root / 'artifacts/experiments/disease_classification/maize/run-0'
    assert plan_of(root, output)['admission']['admitted'] is True
    if change == 'record':
        write_source_table(root, {'pretoria-field': {TRAINING: use(conditions='仅用于教学示范')}})
    else:
        (root / RIGHTS).write_text('renewed evidence', encoding='utf-8')
    # 更新测试映射与开发审核的证据绑定后，新身份仍须重新签发。
    if change == 'evidence':
        # 当前字节变化先因固定预期摘要拒绝；下面显式构造一套重新核实过的合成发布证据，
        # 证明即使新链自洽，原准入仍不覆盖；不从生产代码自动补预期值。
        assert plan_of(root, output)['source_rights']['ok'] is False
        from ml.agrivision_ml.source_rights import original_sample

        sources = read_source_table(root)
        for source in sources:
            for item in source['allowed_uses'].values():
                item['evidence_sha256'] = {RIGHTS: file_sha256(root / RIGHTS)}
        samples = [original_sample({**row, 'source': row['source_version']}) for row in rows_of(root / DATASET)
                   if row['usage'] != 'reference']
        entries = bind_fixture_sources(root, sources, samples, {'path': RIGHTS, 'sha256': file_sha256(root / RIGHTS)})
        (root / 'data/catalog/sources.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in sources), encoding='utf-8')
        write_json(root / SOURCE_MAPPING, {'schema': MAPPING_SCHEMA, 'version': 'fixture-v2', 'entries': entries})
        reviews = [json.loads(line) for line in (root / 'inputs/dev-reviews.jsonl').read_text(encoding='utf-8').splitlines()]
        for review in reviews:
            review['source_files']['review']['sha256'] = file_sha256(root / RIGHTS)
        (root / 'inputs/dev-reviews.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in reviews), encoding='utf-8')
    refused(root, root / 'artifacts/experiments/disease_classification/maize/run-1', monkeypatch, '不覆盖本次运行的身份')
    # 使用权记录和证据文件的内容哈希都在准入身份里。
    identity = plan_of(root, output)['identity']
    assert identity['source_rights']['records']['pretoria-field'][TRAINING]['evidence_path'] == RIGHTS
    assert identity['source_rights']['evidence_sha256'] == {RIGHTS: file_sha256(root / RIGHTS)}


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
        # 实验参数已由决策者确认：单图每轮 2 次、类别内组上限 54、固定训练 4 轮；patience=5 在 4 轮内不会触发。
        assert config['line'] == 'production_candidate'
        assert any('已确认' in item and '固定训练 4 轮' in item for item in config['decisions'])
        assert any('patience=5' in item and '不会触发' in item for item in config['decisions'])
        assert not any('待决策者确认' in item for item in config['decisions'])
    assert c0['sampling'] == e1['sampling'] and c0['decisions'] == e1['decisions']


@pytest.mark.parametrize('fault', ['missing', 'ambiguous_source', 'ambiguous_catalog', 'catalog_hash',
                                  'evidence_hash', 'release', 'unmapped'])
def test_source_mapping_requires_versioned_one_to_one_evidence(tmp_path, fault):
    root, _ = build_root(tmp_path)
    path = root / SOURCE_MAPPING
    mapping = read_json(path)
    if fault == 'missing':
        path.unlink()
    else:
        if fault == 'ambiguous_source':
            mapping['entries'].append(mapping['entries'][0])
        elif fault == 'ambiguous_catalog':
            mapping['entries'][1]['dataset_id'] = mapping['entries'][0]['dataset_id']
        elif fault == 'catalog_hash':
            mapping['entries'][0]['catalog_record_sha256'] = '0' * 64
        elif fault == 'evidence_hash':
            mapping['entries'][0]['evidence'][0]['sha256'] = '0' * 64
        elif fault == 'release':
            del mapping['entries'][0]['source_release']
        else:
            mapping['entries'].pop()
        write_json(path, mapping)
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/check')
    assert plan['source_rights']['ok'] is False
    with pytest.raises(PermissionError, match='权利待核'):
        admissions.export([root / CONFIG], root=root)


def test_source_mapping_uses_explicit_ids_without_punctuation_guessing(tmp_path):
    root, _ = build_root(tmp_path)
    table = read_source_table(root)
    record = next(row for row in table if row['dataset_id'] == 'pretoria-field')
    record['dataset_id'] = 'catalog_pretoria_v1'
    (root / 'data/catalog/sources.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in table), encoding='utf-8')
    mapping = read_json(root / SOURCE_MAPPING)
    entry = next(row for row in mapping['entries'] if row['source_version'] == 'pretoria-field')
    entry.update(dataset_id='catalog_pretoria_v1', catalog_record_sha256=digest(record))
    write_json(root / SOURCE_MAPPING, mapping)
    assert plan_of(root, root / 'artifacts/experiments/disease_classification/maize/check')['source_rights']['ok'] is True
    entry['source_version'] = 'pretoria_field'
    write_json(root / SOURCE_MAPPING, mapping)
    assert plan_of(root, root / 'artifacts/experiments/disease_classification/maize/check')['source_rights']['ok'] is False


@pytest.mark.parametrize('fault, reason', [
    ('pending', 'status_not_accepted'), ('quarantine', 'status_not_accepted'),
    ('opposition', 'unresolved_opposition'), ('quality', 'quality_or_label_checks_missing'),
    ('label', 'label_evidence_missing'), ('review', 'review_evidence_missing_or_conflicting'),
    ('rights', 'rights_unverified'), ('excluded_source', 'source_excluded'),
])
def test_development_rejects_unqualified_rows_and_binds_every_exclusion(tmp_path, fault, reason):
    root, dataset = build_root(tmp_path)
    rows = rows_of(dataset)
    row = next(row for row in rows if row['usage'] == 'dev' and row['label'] == 'b')
    if fault in ('pending', 'quarantine'):
        row['status'] = fault
    elif fault == 'opposition':
        row['votes_oppose'] = 1
    elif fault == 'quality':
        row['trainable_checks']['quality_ok'] = False
    elif fault == 'label':
        row['label_evidence_level'] = 'unknown'
    elif fault == 'review':
        row['review_ref'] = 'inputs/missing.jsonl#' + row['sample_id']
    elif fault == 'excluded_source':
        row['source_version'] = 'plantwild_v1'
    else:
        write_source_table(root, {'plantvillage-maize': {LOCAL_ANALYSIS: use('not_allowed'), TRAINING: use('not_allowed'),
                                                       DISTRIBUTION: use('not_allowed'), DEPLOYMENT: use('not_allowed')}})
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(item) + '\n' for item in rows), encoding='utf-8')
    stamp(dataset)
    before = {path.name: path.read_bytes() for path in dataset.iterdir()}
    checked = experiments.inspect(root / CONFIG, root=root)
    audit = checked['plan']['development_eligibility']
    decision = next(item for item in audit['rows'] if item['sample_id'] == row['sample_id'])
    assert reason in decision['reasons'] and decision['included'] is False
    assert row['sample_id'] not in audit['selected_sample_ids']
    assert audit['original_rows'] == 12 and audit['denominator_sha256']
    assert before == {path.name: path.read_bytes() for path in dataset.iterdir()}


@pytest.mark.parametrize('all_rows', [False, True])
def test_missing_eligible_development_classes_block_export_sign_and_execution(tmp_path, monkeypatch, all_rows):
    root, dataset = build_root(tmp_path)
    _, exported, receipt = admit(root)
    rows = rows_of(dataset)
    for row in rows:
        if row['usage'] == 'dev' and (all_rows or row['label'] == 'b'):
            row['status'] = 'pending'
    (dataset / 'manifest.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
    stamp(dataset)
    plan = plan_of(root, root / 'artifacts/experiments/disease_classification/maize/check')
    assert plan['development_eligibility']['missing_labels'] == (['a', 'b'] if all_rows else ['b'])
    with pytest.raises(PermissionError, match='开发集资格不足'):
        admissions.export([root / CONFIG], root=root)
    with pytest.raises(PermissionError, match='开发集资格不足'):
        admissions.sign(exported, receipt, root=root)
    refused(root, root / 'artifacts/experiments/disease_classification/maize/check', monkeypatch, '开发集资格不足')


def test_simulation_and_formal_entry_select_identical_development_ids_without_training(tmp_path, monkeypatch):
    from ml.agrivision_ml.development_eligibility import qualify_development
    from ml.agrivision_ml.frozen_dataset import verify_frozen_manifest

    root, dataset = build_root(tmp_path)
    monkeypatch.setattr(training, 'train', unexpected)
    original = verify_frozen_manifest(dataset, version=VERSION, root=root, data_root=root, labels=['a', 'b'])
    selected, diagnostic = qualify_development(original['rows'], ['a', 'b'], root=root, line='research', crop='maize')
    checked = experiments.inspect(root / CONFIG, root=root)
    assert checked['plan']['development_eligibility'] == diagnostic
    assert sorted(row['sample_id'] for row in checked['rows'] if row['split'] == 'val') == diagnostic['selected_sample_ids']
    assert sorted(row['sample_id'] for row in selected) == diagnostic['selected_sample_ids']
    assert diagnostic['selected_rows'] == 11 and diagnostic['excluded_rows'] == 1
    # 正式前置检查只核对，不调用train；用测试身份签发后其分母仍与诊断完全相同。
    admit(root)
    formal = experiments.preflight(root / CONFIG, root / 'artifacts/experiments/disease_classification/maize/check', root=root)
    assert formal['execution']['development']['denominator_sha256'] == diagnostic['denominator_sha256']


def test_resolution_report_separates_failures_and_deduplicates_successes():
    attempts = [dict(input_size=size, batch_size=2, accumulation_steps=2, outcome=outcome) for size, outcome in (
        (384, 'out_of_memory'), (320, 'out_of_memory'), (320, 'out_of_memory'), (256, 'trained'), (256, 'trained'))]
    report = experiments.resolution_results(attempts, 384)
    assert report['lower_resolution_attempts'] == [256]
    assert [item['input_size'] for item in report['out_of_memory_attempts']] == [384, 320, 320]
    assert report['fell_back'] is True and report['comparable_at_configured_resolution'] is False


def test_latency_report_states_first_two_training_images_per_class_without_measuring(tmp_path, monkeypatch):
    from ml.agrivision_ml import benchmark

    settings = read_json(experiments.ROOT / CONFIG)['report']['cpu_latency']
    received = []

    def measured(*_args, **keywords):
        received.append(keywords)
        return {'threads': 2, 'images': 8, 'input_size': 224, 'latency_ms': {'p50': 1, 'p95': 2}, 'scope': 'fixture'}

    monkeypatch.setattr(benchmark, 'benchmark', measured)
    checked = {'config': {'report': {'cpu_latency': settings}}, 'data_root': tmp_path}
    report = experiments.measure_latency(checked, tmp_path / 'bundle', tmp_path / 'manifest.csv')
    assert received == [settings] and report['images_per_class'] == 2 and report['images'] == 8
    assert report['selection'] == 'train 划分中每个类别按清单顺序最前的 2 张图片，共 8 张'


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

@pytest.mark.parametrize('candidate_latency,direction', [(5., 'faster'), (10., 'unchanged'), (50., 'slower'), (None, 'unmeasured')])
def test_performance_direction_is_true_but_never_changes_quality_verdict(candidate_latency, direction):
    baseline = synthetic_scoped_comparison_report()
    baseline['cpu_latency'] = {'p95_ms': 10.}
    candidate = synthetic_scoped_comparison_report()
    candidate['cpu_latency'] = None if candidate_latency is None else {'p95_ms': candidate_latency}
    result = experiments.compare_with_baseline(candidate, baseline)
    assert not any(result['quality_regressed'].values()) and not any(result['regressed'].values())
    timing = result['performance_changes']['cpu_p95_ms']
    assert timing['direction'] == direction
    assert timing['difference'] == (None if candidate_latency is None else candidate_latency - 10.)
    assert timing['higher_cost'] is (None if candidate_latency is None else candidate_latency > 10.)
    assert 'quality_veto_only' in result['regressed_scope']


def test_quality_decline_is_not_hidden_by_improved_latency():
    baseline, candidate = synthetic_scoped_comparison_report(), synthetic_scoped_comparison_report()
    baseline['cpu_latency'], candidate['cpu_latency'] = {'p95_ms': 100.}, {'p95_ms': 1.}
    candidate['development_set']['macro_f1'] -= .1
    result = experiments.compare_with_baseline(candidate, baseline)
    assert result['performance_changes']['cpu_p95_ms']['direction'] == 'faster'
    assert result['quality_regressed']['development_macro_f1'] and any(result['regressed'].values())


def test_missing_cpu_latency_is_optional_configuration(tmp_path):
    root, _ = build_root(tmp_path)
    config = read_json(root / CONFIG)
    del config['report']['cpu_latency']
    write_json(root / CONFIG, config)
    experiments.load_config(root / CONFIG, root=root)
    config['report']['cpu_latency'] = None
    write_json(root / CONFIG, config)
    experiments.load_config(root / CONFIG, root=root)


def test_oom_downgrade_request_uses_only_synthetic_arguments(tmp_path, monkeypatch):
    checked = {'config': {'train': {'input_size': 224, 'batch_size': 4, 'accumulation_steps': 2,
        'fallbacks': [{'input_size': 224, 'batch_size': 2, 'accumulation_steps': 4},
                      {'input_size': 192, 'batch_size': 4, 'accumulation_steps': 2}]}},
        'plan': {'identity': {'dataset_identity': 'synthetic-only'}}}
    seen = []
    monkeypatch.setattr(experiments, 'training_arguments', lambda _checked, attempt, _files: attempt)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    def fail(attempt):
        seen.append(attempt)
        raise torch.cuda.OutOfMemoryError('synthetic OOM; no GPU allocated')
    monkeypatch.setattr(training, 'train', fail)
    attempts = []
    with pytest.raises(experiments.ExperimentRejected, match='A100'):
        experiments.train_attempts(checked, tmp_path, attempts)
    assert seen == [(224, 4, 2), (224, 2, 4)]
    card = read_json(tmp_path / 'a100-compute-request.json')
    assert card['dataset_identity'] == 'synthetic-only' and not card['rental_authorized']
    assert len(card['failed_attempts']) == 2

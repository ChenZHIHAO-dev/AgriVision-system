"""Write the local training data index without moving or copying any source image."""
from __future__ import annotations
import csv, hashlib, json
from datetime import datetime, timezone, timedelta
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def fingerprint(path):
    if not path.is_file():return None
    digest=hashlib.sha256()
    with path.open('rb')as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

def relative(path):
    try: return path.resolve().relative_to(ROOT).as_posix()
    except ValueError: return str(path)

def normalize(value):
    path = Path(str(value).replace('\\', '/'))
    if path.is_absolute(): return path
    return ROOT / path

def source_summary(path):
    if not path.is_file(): return None
    rows = list(csv.DictReader(path.open(encoding='utf-8-sig')))
    return {'path':relative(path),'sha256':fingerprint(path),'records':len(rows),
      'by_source':dict(Counter(row.get('source') or 'unspecified' for row in rows)),
      'licenses':dict(Counter(row.get('license') or 'unspecified' for row in rows))}

def inventory():
    folders=[]
    for directory in sorted((ROOT/'data').iterdir()):
        if not directory.is_dir(): continue
        prepared=directory/'prepared'
        manifest=prepared/'manifest.csv'
        rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig'))) if manifest.is_file() else []
        folders.append({'id':directory.name,'path':relative(directory),'subdirectories':sorted(p.name for p in directory.iterdir() if p.is_dir()),
          'prepared_manifest':relative(manifest) if manifest.is_file() else None,'manifest_sha256':fingerprint(manifest),
          'labels':relative(prepared/'labels.json') if (prepared/'labels.json').is_file() else None,'labels_sha256':fingerprint(prepared/'labels.json'),
          'images':len(rows),'groups':len({r['group'] for r in rows}), 'counts':dict(Counter(r['label'] for r in rows)),
          'splits':dict(Counter(r['split'] for r in rows)), 'sources_table':relative(prepared/'sources.csv') if (prepared/'sources.csv').is_file() else None,
          'source_provenance':source_summary(prepared/'sources.csv'),
          'task_entry':relative(directory/'README.md')if(directory/'README.md').is_file()else None,
          'declared_data_root':json.loads((prepared/'manifest.report.json').read_text(encoding='utf8')).get('data_root')if(prepared/'manifest.report.json').is_file()else None,
          'role': 'frozen_task_dataset' if rows else {'knowledge':'reference-document-cache-not-model-training','manual-tests':'manual-regression-inputs-not-training'}.get(directory.name,'source-or-pending-dataset')})
        detection_manifest=directory/'optima-detection/prepared/manifest.json'
        if directory.name=='carrot'and detection_manifest.is_file():
            detection_rows=json.loads(detection_manifest.read_text(encoding='utf-8'))
            folders[-1].update(prepared_manifest=relative(detection_manifest),manifest_sha256=fingerprint(detection_manifest),
              task='disease_detection',images=len(detection_rows),groups=len({r['group_id']for r in detection_rows}),
              counts=dict(Counter(r['label']for r in detection_rows)),splits=dict(Counter(r['split']for r in detection_rows)),
              boxes=sum(len(r['boxes_xyxy'])for r in detection_rows),
              split_boxes={split:sum(len(r['boxes_xyxy'])for r in detection_rows if r['split']==split)for split in ['train','val','test']},
              declared_data_root='data',role='frozen_detection_dataset',
              task_entry=relative(ROOT/'scripts/carrot_disease/README.md'),
              annotation_files={split:{'path':relative(detection_manifest.parent/('coco-'+split+'.json')),
                'sha256':fingerprint(detection_manifest.parent/('coco-'+split+'.json'))}for split in ['train','val','test']})
    models=[]
    for directory in sorted((ROOT/'artifacts/models').iterdir()):
        if not directory.is_dir() or directory.name.startswith('.'):continue
        metadata=directory/'metadata.json'
        if not metadata.is_file():continue
        item=json.loads(metadata.read_text(encoding='utf-8'))
        config=item.get('training_config',{})
        files={key: {'path':relative(normalize(config[key])),'exists':normalize(config[key]).exists(),'sha256':fingerprint(normalize(config[key]))} for key in ['data_root','manifest','labels'] if config.get(key)}
        # Preserve original run paths. Resolve only the documented wheat move after exact manifest identity verification.
        current_prepared=ROOT/'data'/directory.name/'prepared'
        declared=item.get('manifest_sha256')
        if directory.name=='wheat' and declared and fingerprint(current_prepared/'manifest.csv')==declared:
            for key,suffix in [('data_root','images'),('manifest','manifest.csv'),('labels','labels.json')]:
                if key in files and not files[key]['exists']:
                    moved=current_prepared/suffix
                    files[key]['verified_current_path']=relative(moved)
                    files[key]['verified_current_sha256']=fingerprint(moved)
                    files[key]['resolution']='documented original wheat-leaf-spike-03 move; exact manifest SHA matches metadata'
        models.append({'task':directory.name,'version':item.get('version'),'architecture':item.get('architecture'),'labels':item.get('labels'),
          'label_names':item.get('label_names'),'field_verified':item.get('field_verified'), 'metadata':relative(metadata),'metadata_sha256':fingerprint(metadata),
          'weights':relative(directory/'weights.pt'),'declared_weights_sha256':item.get('weights_sha256'),'actual_weights_sha256':fingerprint(directory/'weights.pt'),
          'training_inputs':files,'manifest_sha256_declared':item.get('manifest_sha256'),
          'preview_source_identity':item.get('preview_release',{}).get('source_identity'),
          'source_provenance':source_summary(current_prepared/'sources.csv'),
          'note':'metadata is authoritative; prepared manifest and development-fold manifest are different artifacts'})
    candidates=[]
    expansion=ROOT/'data/crop-identification/expansion'
    for manifest in sorted(expansion.glob('**/prepared/manifest.csv')) if expansion.exists() else []:
        rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig')))
        candidates.append({'path':relative(manifest.parent),'manifest_sha256':fingerprint(manifest),
          'images':len(rows),'counts':dict(Counter(r['label']for r in rows)),
          'splits':dict(Counter(r['split']for r in rows)),'source_provenance':source_summary(manifest.parent/'sources.csv'),
          'status':'development candidate only; old images referenced in place; not active bundle'})
    source_collections=[]
    if expansion.exists():
        bangla=expansion/'sources/banglaveg-v4/inventory.json'
        if bangla.exists():
            source=json.loads(bangla.read_text(encoding='utf-8'))
            source_collections.append({key:source[key]for key in ['dataset','archive','archive_sha256','archive_bytes','selected_classes','decoded','counts','unique_sha256','status']})
        collection=expansion/'review/collection.json'
        if collection.exists():
            source=json.loads(collection.read_text(encoding='utf-8'))
            source_collections.append({'path':relative(collection),'sha256':fingerprint(collection),'images':len(source['images']),
              'counts':dict(Counter((r['source']+':'+r['label'])for r in source['images'])),'failures':source['failures'],
              'status':'growing candidate collection; fixed prepared sources.csv and manifest identify the actual trained cohort'})
    candidate_bundles=[]
    metadata_paths=[p for family in ['crop-expansion','radish-disease']for p in(ROOT/'artifacts/experiments'/family).glob('**/bundle/metadata.json')]
    metadata_paths+=list((ROOT/'artifacts/experiments/carrot-disease').glob('*/metadata.json'))
    for metadata in sorted(metadata_paths):
        source=json.loads(metadata.read_text(encoding='utf-8'))
        candidate_bundles.append({'metadata':relative(metadata),'weights':relative(metadata.parent/'weights.pt'),'weights_sha256':fingerprint(metadata.parent/'weights.pt'),
          'task':source.get('task','disease_classification'),'architecture':source['architecture'],
          'labels':source['labels'],'training_config':source.get('training_config',{}),
          'execution_recipe':relative(metadata.parent/'execution-recipe.json')if(metadata.parent/'execution-recipe.json').is_file()else None,
          'threshold_selection_eligible':source.get('threshold_selection_eligible'),
          'manifest_sha256':source['manifest_sha256'],'development_only':source['development_only'],'field_verified':source.get('field_verified',False)})
    evaluation_cohorts=[]
    round2=expansion/'round2'
    for name,manifest_name,role in [
      ('prepared','frozen-final779.csv','original14 final regression; never train/select/calibrate'),
      ('challenge','manifest.csv','new-source general challenge; frozen before predictions'),
      ('root-challenge-v2','manifest.csv','real visible roots; official1024 derivative inputs; frozen before predictions'),
      ('unsupported-stress','manifest.csv','outside16 classes; no training/selection/calibration')]:
        manifest=round2/name/manifest_name
        if not manifest.is_file():continue
        rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig')))
        source_path=manifest.parent/('frozen-final779-sources.csv' if manifest_name!='manifest.csv' else 'sources.csv')
        source_rows=list(csv.DictReader(source_path.open(encoding='utf-8-sig'))) if source_path.exists()else []
        evaluation_cohorts.append({'path':relative(manifest),'manifest_sha256':fingerprint(manifest),'role':role,
          'images':len(rows),'groups':len({r['group']for r in rows}),'counts':dict(Counter(r['label']for r in rows)),
          'source_provenance':source_summary(source_path),'domains':dict(Counter(r.get('domain')or'unknown'for r in source_rows)),
          'root_variants':dict(Counter(r.get('root_variant')or'unknown'for r in source_rows))})
    for name,filename in [('pixelcroprobot','collection.json'),('vzt878hwdn','collection.json'),('commons-root-v2','preview-collection.json')]:
        collection=round2/'sources'/name/filename
        if not collection.is_file():continue
        source=json.loads(collection.read_text(encoding='utf-8'));images=source.get('images',[])
        source_collections.append({'path':relative(collection),'sha256':fingerprint(collection),'images':len(images),
          'counts':dict(Counter(r.get('label')or'unspecified'for r in images)),
          'failed_or_unverified':len(source.get('failures',source.get('unverified',[]))),
          'status':'source acquisition inventory; actual approved role and subset are fixed by corresponding manifest/sources tables'})
    return {'schema_version':1,'generated_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),'policy':'Index only; never moves images, rewrites splits or registers candidate models. Regenerate with python scripts/inventory_training_data.py.','folders':folders,'active_local_model_bundles':models,'expansion_candidates':candidates,'expansion_source_collections':source_collections,'development_candidate_bundles':candidate_bundles,
      'expansion_evaluation_cohorts':evaluation_cohorts,'expansion_round2_entry':relative(round2/'README.md'),
      'expansion_round2_code_provenance':{'path':relative(round2/'data-code-provenance.json'),'sha256':fingerprint(round2/'data-code-provenance.json')}}

if __name__=='__main__':
    result=inventory()
    target=ROOT/'data/INVENTORY.json';target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    lines=['# 当前本地模型与训练数据映射','','自动生成：`python scripts/inventory_training_data.py`。完整 SHA、标签、来源及许可计数见 [INVENTORY.json](INVENTORY.json)。历史训练路径原样记录；不修改 metadata。','','| 任务 | 架构 / 类数 | 模型包 | 训练清单（当前可用路径） | 标签 | 来源表 |','| --- | --- | --- | --- | --- | --- |']
    for model in result['active_local_model_bundles']:
        inputs=model['training_inputs']
        pick=lambda key:inputs.get(key,{}).get('verified_current_path')or inputs.get(key,{}).get('path')or '未记录'
        lines.append('| '+ ' | '.join([model['task'],str(model['architecture'])+' / '+str(len(model['labels']or [])),model['metadata'],pick('manifest'),pick('labels'),(model.get('source_provenance')or{}).get('path','未记录')])+' |')
    lines.extend(['','小麦 run 当时使用 `data/wheat-leaf-spike-03`，后来原地移动到 `data/wheat/prepared`。索引仅在当前 manifest SHA 与 metadata 声明完全相同后给出映射。作物识别当前包使用的是开发折 fold-1 清单，不能把 prepared 的 train/val 比例直接视为该权重实际训练输入。','','本地回归基线种类模型保留14类（云端当前16类见docs/crop-expansion-catalog.json）：'+ '、'.join(next(m['label_names'][label]for m in result['active_local_model_bundles']if m['task']=='crop-identification')for label in next(m['labels']for m in result['active_local_model_bundles']if m['task']=='crop-identification'))+'。本索引不以本地包推断当前云端；萝卜叶片病虫害是独立task，见data/radish/README.md。',''])
    lines.extend(['## 新增根菜病害候选（未启用）','','胡萝卜为目标检测JSON/COCO清单，萝卜为叶片分类CSV清单；不能混成同一类准确率。真实结果与未启用原因见docs/root-crop-diagnosis-status.md。','','| 候选metadata | 架构 | 标签 | 仅开发 | 执行配方 |','| --- | --- | --- | --- | --- |'])
    for candidate in result['development_candidate_bundles']:
        if not any(name in candidate['metadata']for name in ['radish-disease','carrot-disease']):continue
        lines.append('| '+' | '.join([candidate['metadata'],candidate['architecture'],', '.join(candidate['labels']),str(candidate['development_only']),candidate.get('execution_recipe')or'包内training_config/recipe-lock.json'])+' |')
    (ROOT/'data/MODEL-MAP.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'index':relative(target),'data_folders':len(result['folders']),'model_bundles':len(result['active_local_model_bundles'])}))

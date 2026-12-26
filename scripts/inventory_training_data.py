"""Write the local training data index without moving or copying any source image."""
from __future__ import annotations
import csv, hashlib, json, zipfile
from datetime import datetime, timezone, timedelta
from collections import Counter
from pathlib import Path

try:
    from scripts.audit_dataset_layout import manifest_catalog
except ModuleNotFoundError:
    from audit_dataset_layout import manifest_catalog

ROOT = Path(__file__).resolve().parents[1]
STATUS_DOCUMENT = 'docs/model-status.md'
CURRENT_CROP_BUNDLE = 'artifacts/experiments/crop-expansion/round2/internal-preview'


class HistoricalFiles:
    """Read history in place; never extract it or keep a Windows ZIP handle open.

    The cleanup archive is verified once before publication. Its manifest supplies
    archived-file hashes; generating this index does not rehash every old weight.
    Small JSON payloads are read through ZipFile, which also checks their CRC.
    """

    def __init__(self, root=ROOT, archive=None):
        self.root = root.resolve()
        self.archive = archive or self.root / 'artifacts/history.zip'
        self.entries = {}
        self.records = {}
        self.manifest = {}
        if self.archive.is_file():
            with zipfile.ZipFile(self.archive) as stream:
                self.entries = {item.filename: item for item in stream.infolist() if not item.is_dir()}
                if '_cleanup/manifest.json' in self.entries:
                    self.manifest = json.loads(stream.read('_cleanup/manifest.json').decode('utf-8-sig'))
                    self.records = {item['path']: item for item in self.manifest.get('files', [])}

    def key(self, path):
        try:
            return path.resolve().relative_to(self.root).as_posix()
        except ValueError:
            return None

    def exists(self, path):
        key = self.key(path)
        return path.exists() or bool(key and (key in self.entries or any(
            name.startswith(key.rstrip('/') + '/') for name in self.entries)))

    def read_json(self, path):
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8-sig'))
        key = self.key(path)
        if key not in self.entries:
            raise FileNotFoundError(path)
        with zipfile.ZipFile(self.archive) as stream:
            return json.loads(stream.read(key).decode('utf-8-sig'))

    def location(self, path, *, hash_contents=True):
        key = self.key(path)
        item = {'path': key or str(path), 'exists': self.exists(path), 'archived': False}
        if path.exists():
            if path.is_file():
                item['bytes'] = path.stat().st_size
                if hash_contents:
                    item.update(sha256=fingerprint(path), hash_source='current_disk_bytes')
            return item
        if not item['exists']:
            return item
        item.update(archived=True, archive=self.key(self.archive) or str(self.archive),
                    zip_entry=key, hash_recomputed_by_this_index=False)
        info = self.entries.get(key)
        if info is None:
            item['type'] = 'archive_directory_prefix'
            return item
        item.update(bytes=info.file_size, zip_crc32=f'{info.CRC:08x}')
        record = self.records.get(key)
        if record:
            if record.get('size') != info.file_size:
                raise ValueError(f'Archive manifest/file size mismatch: {key}')
            item.update(sha256=record['sha256'], hash_source='verified_archive_manifest',
                        archive_manifest='_cleanup/manifest.json',
                        archive_manifest_recorded_at=self.manifest.get('verified_at') or
                        self.manifest.get('created_utc') or self.manifest.get('created_at') or self.manifest.get('generated_at'))
        elif hash_contents:
            # Small reports from a legacy ZIP without a manifest can still be checked.
            # Large archived weights never enter this fallback from bundle indexing.
            with zipfile.ZipFile(self.archive) as stream:
                item.update(sha256=hashlib.sha256(stream.read(key)).hexdigest(),
                            hash_source='archive_bytes', hash_recomputed_by_this_index=True)
        return item

    def model_metadata_paths(self):
        prefix = 'artifacts/experiments/'
        paths = set((self.root / prefix).glob('**/metadata.json'))
        paths.update(self.root / name for name in self.entries if
                     name.endswith('/metadata.json') and
                     (name.startswith(prefix) or name.startswith('artifacts/models/.previous-wheat/')))
        return sorted(paths)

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

def leaf_workspace_summary(history):
    """Index frozen leaf inputs only; never infer candidate activation from their location."""
    base=ROOT/'data/crop-identification/leaf-expansion'
    manifest=base/'prepared/manifest.csv'
    if not manifest.is_file():return None
    rows=list(csv.DictReader(manifest.open(encoding='utf-8-sig')))
    sources=base/'prepared/sources.csv'
    source_rows=list(csv.DictReader(sources.open(encoding='utf-8-sig')))
    report_path=base/'prepared/manifest.report.json'
    report=json.loads(report_path.read_text(encoding='utf-8'))
    if fingerprint(manifest)!=report['manifest_sha256']or fingerprint(sources)!=report['sources_sha256']:
        raise ValueError('Leaf training input identity differs from its frozen report')
    lock_path=base/'evaluation/cohorts.json'
    cohorts=[]
    if lock_path.is_file():
        lock=json.loads(lock_path.read_text(encoding='utf-8'))
        for item in lock['cohorts']:
            current=normalize(item['manifest']);table=normalize(item['sources'])
            if fingerprint(current)!=item['manifest_sha256']or fingerprint(table)!=item['sources_sha256']:
                raise ValueError('Leaf evaluation identity differs from its frozen lock')
            cohort_rows=list(csv.DictReader(current.open(encoding='utf-8-sig')))
            table_rows=list(csv.DictReader(table.open(encoding='utf-8-sig')))
            cohorts.append({**item,'images':len(cohort_rows),'groups':len({r['group']for r in cohort_rows}),
              'counts':dict(Counter(r['label']for r in cohort_rows)),
              'domains':dict(Counter(r.get('domain')or'unknown'for r in table_rows)),
              'source_provenance':source_summary(table)})
    retained=[]
    for filename,role in [
      ('frozen-final779.csv','previously seen old14 regression; never train/select/calibrate'),
      ('root-regression82.csv','previously seen visible-root regression; never train/select/calibrate'),
      ('radish-same-source-held-leaf.csv','same-source held-leaf species transfer; not a new external source'),
      ('radish-prior-disease-mosaic.csv','held radish species check; no mosaic diagnosis claim')]:
        path=base/'prepared'/filename
        if not path.is_file():continue
        cohort_rows=list(csv.DictReader(path.open(encoding='utf-8-sig')))
        retained.append({'path':relative(path),'manifest_sha256':fingerprint(path),'role':role,
          'images':len(cohort_rows),'groups':len({r['group']for r in cohort_rows})})
    final_path=ROOT/'artifacts/experiments/crop-leaf/retention-20261128/final-comparison.json'
    final_summary=None
    if history.exists(final_path):
        final=history.read_json(final_path)
        final_summary={**history.location(final_path),
          'reported_status':{key:final.get(key)for key in ['selected_by_validation_only',
            'all_regression_gates_pass','active_weights_replaced','field_verified','model_or_gate_retuned_after_final']}}
    candidate_directory=ROOT/'artifacts/experiments/crop-leaf/retention-20261128'
    return {'entry':STATUS_DOCUMENT,'task':'crop_species_identification',
      'status':('not active; frozen final regression gate failed; current16 retained' if final_summary and final_summary['reported_status']['all_regression_gates_pass'] is False else 'isolated development candidates; final review required; not active by this index'),
      'final_report':final_summary,
      'data_root':'.','prepared_manifest':relative(manifest),'manifest_sha256':fingerprint(manifest),
      'labels':relative(base/'prepared/labels.json'),'labels_sha256':fingerprint(base/'prepared/labels.json'),
      'images':len(rows),'splits':dict(Counter(r['split']for r in rows)),
      'counts':dict(Counter(r['label']for r in rows)),
      'source_provenance':source_summary(sources),
      'domains':dict(Counter(r.get('domain')or'unknown'for r in source_rows)),
      'current16_reference':{'bundle':CURRENT_CROP_BUNDLE,
        'audit':relative(base/'current16-coverage.json'),'audit_sha256':fingerprint(base/'current16-coverage.json')},
      'candidate_artifact_directory':relative(candidate_directory),
      'candidate_location':history.location(candidate_directory,hash_contents=False),
      'active':False,
      'evaluation_lock':{'path':relative(lock_path),'sha256':fingerprint(lock_path)},
      'evaluation_freeze_report':{'path':relative(base/'evaluation/freeze-report.json'),'sha256':fingerprint(base/'evaluation/freeze-report.json')},
      'evaluation_cohorts':cohorts,'retained_evaluation_inputs':retained,
      'scope_limits':['Single leaf, foliage-only, manual ROI and same-source transfer must be reported separately.',
        'Manual ROIs are already-localized leaf inputs, not native phone photos or additional independent plants.',
        'Taiwan leaf cohort has one conservative source group; image count is not independent plant count.',
        'Leaf identity does not determine white/red radish root cultivar or diagnose disease.']}


def inventory():
    history=HistoricalFiles()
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
          'task_entry':STATUS_DOCUMENT,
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
              task_entry=STATUS_DOCUMENT,
              annotation_files={split:{'path':relative(detection_manifest.parent/('coco-'+split+'.json')),
                'sha256':fingerprint(detection_manifest.parent/('coco-'+split+'.json'))}for split in ['train','val','test']})
    models=[]
    for directory in sorted((ROOT/'artifacts/models').iterdir()):
        if not directory.is_dir() or directory.name.startswith('.'):continue
        metadata=directory/'metadata.json'
        if not metadata.is_file():continue
        item=json.loads(metadata.read_text(encoding='utf-8'))
        config=item.get('training_config',{})
        files={key:history.location(normalize(config[key])) for key in ['data_root','manifest','labels'] if config.get(key)}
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
        preview_source=item.get('preview_release',{}).get('source_identity') or {}
        models.append({'task':directory.name,'version':item.get('version'),'architecture':item.get('architecture'),'labels':item.get('labels'),
          'label_names':item.get('label_names'),'field_verified':item.get('field_verified'), 'metadata':relative(metadata),'metadata_sha256':fingerprint(metadata),
          'weights':relative(directory/'weights.pt'),'declared_weights_sha256':item.get('weights_sha256'),'actual_weights_sha256':fingerprint(directory/'weights.pt'),
          'training_inputs':files,'manifest_sha256_declared':item.get('manifest_sha256'),
          'preview_source_identity':preview_source,
          'preview_source_location':history.location(normalize(preview_source['source_bundle']),hash_contents=False)if preview_source.get('source_bundle')else None,
          'source_provenance':source_summary(current_prepared/'sources.csv'),
          'deployment_role':('old14_local_teacher_and_regression_baseline_not_current_cloud'if directory.name=='crop-identification'else'local_model_package'),
          'note':'Local files do not infer live cloud state. Prepared and development-fold manifests differ; archived inputs stay addressable without extraction.'})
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
    for metadata in history.model_metadata_paths():
        if relative(metadata.parent)==CURRENT_CROP_BUNDLE:continue
        source=history.read_json(metadata)
        if not {'architecture','labels'}<=source.keys():continue
        location=history.location(metadata)
        weights=metadata.parent/'weights.pt'
        weight_location=history.location(weights,hash_contents=False)
        recipe=metadata.parent/'execution-recipe.json'
        candidate_bundles.append({'metadata':relative(metadata),'metadata_location':location,
          'archived':location['archived'],'active':False,
          'status':'historical or development evidence only; archived metadata flags never activate a model',
          'weights':relative(weights),'weights_location':weight_location,
          'weights_sha256':weight_location.get('sha256')or source.get('weights_sha256'),
          'weights_hash_source':weight_location.get('hash_source')or('metadata_declaration'if source.get('weights_sha256')else None),
          'task':source.get('task','disease_classification'),'crop':source.get('crop'),'architecture':source['architecture'],
          'labels':source['labels'],'version':source.get('version'),'training_config':source.get('training_config',{}),
          'execution_recipe':history.location(recipe)if history.exists(recipe)else None,
          'threshold_selection_eligible':source.get('threshold_selection_eligible'),
          'manifest_sha256':source.get('manifest_sha256'),'development_only':source.get('development_only'),'field_verified':source.get('field_verified',False)})
    cloud_metadata=ROOT/CURRENT_CROP_BUNDLE/'metadata.json'
    current_crop_reference=None
    if cloud_metadata.is_file():
        source=json.loads(cloud_metadata.read_text(encoding='utf-8'))
        current_crop_reference={'bundle':CURRENT_CROP_BUNDLE,'archived':False,
          'role':'documented cloud16 local counterpart; not inferred from the old14 local teacher path',
          'version':source.get('version'),'labels':source.get('labels'),
          'metadata':history.location(cloud_metadata),
          'weights':history.location(cloud_metadata.parent/'weights.pt'),
          'field_verified':source.get('field_verified',False),'status_document':STATUS_DOCUMENT}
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
    return {'schema_version':2,'generated_at':datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),'policy':'Machine index only; never moves images, rewrites splits or registers models. Archived hashes come from the once-verified cleanup manifest and are not rehashed on each index generation. Regenerate with python scripts/inventory_training_data.py.',
      'usage_document':'README.md','status_document':STATUS_DOCUMENT,
      'manifest_catalog':manifest_catalog(ROOT),
      'history_archive':{'path':'artifacts/history.zip','exists':history.archive.is_file(),'entries':len(history.entries),
        'manifest':'_cleanup/manifest.json'if history.manifest else None,
        'verification_recorded_at':history.manifest.get('verified_at')or history.manifest.get('created_utc')or history.manifest.get('created_at')or history.manifest.get('generated_at'),
        'archived_file_hashes_recomputed_by_this_index':False},
      'folders':folders,'active_local_model_bundles':models,'current_cloud_crop_reference':current_crop_reference,
      'expansion_candidates':candidates,'expansion_source_collections':source_collections,'development_candidate_bundles':candidate_bundles,
      'leaf_recognition_workspace':leaf_workspace_summary(history),'expansion_evaluation_cohorts':evaluation_cohorts,'expansion_round2_entry':STATUS_DOCUMENT,
      'expansion_round2_code_provenance':{'path':relative(round2/'data-code-provenance.json'),'sha256':fingerprint(round2/'data-code-provenance.json')}}

if __name__=='__main__':
    result=inventory()
    target=ROOT/'data/INVENTORY.json';target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'index':relative(target),'data_folders':len(result['folders']),'model_bundles':len(result['active_local_model_bundles'])}))

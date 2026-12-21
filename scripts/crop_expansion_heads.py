"""Thin, independently gated frozen-parent crop expansion orchestration.

All image encoding and optimization are delegated to existing shared modules.
Only reviewed train/known-val coordinates are consumed; sealed tests stay sealed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ml.agrivision_ml.review import has_accepted_reviewer

BASE_PHASES = ('features', 'affine', 'retained', 'select', 'export')
CALIBRATED_PHASES = ('retained-calibrated', 'select-calibrated', 'export-calibrated')
PHASES = BASE_PHASES + CALIBRATED_PHASES
CALIBRATION_POLICY = {'parent_correct_subset':'fixed_parent_correct_749', 'frozen_prefix':16,
                      'suffix_classes':8, 'epsilon':.001, 'delta_rule':'max(0,max(new8max-old16max))+epsilon',
                      'calibration_split':'val', 'require_trained_epoch':True}
SAMPLING_POLICY = {'class':'equal', 'role':'available', 'group_power':.5,
                   'max_row_weight_ratio':4, 'cell_fields':['label','role'],
                   'source_quotas':False, 'replacement':True}
FIELDS = ('path', 'label', 'group', 'sha256', 'split', 'archive', 'member', 'crop_box')
CODE = ('scripts/crop_expansion_heads.py', 'ml/agrivision_ml/review.py', 'ml/agrivision_ml/linear_probe.py',
        'ml/agrivision_ml/head_adaptation.py', 'ml/agrivision_ml/model.py',
        'ml/agrivision_ml/inference.py', 'ml/agrivision_ml/organ.py', 'ml/agrivision_ml/leaf_gate.py', 'ml/agrivision_ml/train.py',
        'ml/agrivision_ml/augmentation.py', 'ml/agrivision_ml/sampling.py',
        'ml/agrivision_ml/adaptation.py', 'ml/agrivision_ml/ood.py', 'ml/agrivision_ml/gpu_queue.py',
        'ml/agrivision_ml/__init__.py', 'ml/agrivision_ml/preprocessing/__init__.py',
        'ml/agrivision_ml/preprocessing/images.py', 'ml/agrivision_ml/preprocessing/image_sources.py',
        'ml/agrivision_ml/experiment_report.py', 'scripts/audit_training_overlap.py',
        'scripts/Invoke-BoundedWorker.ps1')


def confined(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Crop expansion path escapes repository')
    return path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def row_id(row):
    return json.dumps([row.get(key, '') for key in FIELDS], separators=(',', ':'))


def cohorts(root, config):
    result = {}
    seen_sha, groups = set(), {}
    for name in ('train', 'regression', 'new_val'):
        spec = config['manifests'][name]
        with confined(root, spec['path']).open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        split = 'train' if name == 'train' else 'val'
        if len(rows) != spec['count'] or not rows:
            raise ValueError('Declared crop cohort count differs')
        for row in rows:
            if (row['split'] != split or row['label'] not in config['labels'] or not row['group']
                    or len(row['sha256']) != 64 or any(c not in '0123456789abcdef' for c in row['sha256'])
                    or row['sha256'] in seen_sha):
                raise ValueError('Crop row identity/role/label or raw-SHA uniqueness differs')
            seen_sha.add(row['sha256'])
            for key in [('group', row['group']), *([('physical', row['physical_component'])] if row.get('physical_component') else [])]:
                if key in groups and groups[key] != split:
                    raise ValueError('Crop physical/capture group crosses train and val')
                groups[key] = split
            if row.get('organ_head_flags_changed', '').lower() == 'true':
                raise ValueError('Crop membership cannot alter organ quality flags')
        result[name] = rows
    if {r['label'] for r in result['train']} != set(config['labels']):
        raise ValueError('Train must cover every declared crop, including legacy okra')
    return result


def dependencies(root, config, phase):
    required = {config['parent_bundle'] + '/weights.pt', config['parent_bundle'] + '/metadata.json',
                config['method_review'], config['method_plan'], config['legacy_labels']}
    required.update(spec['path'] for spec in config['manifests'].values())
    base = config['output']
    if phase != 'features':
        required.update(base + '/features/' + n for n in ('features.npz', 'receipt.json', 'parent-baseline.json'))
        required.update((config['sampling_review'],config['sampling_diagnostics']))
    if phase in CALIBRATED_PHASES:
        required.update((config['calibration_review'],config['calibration_proposal'],config['parent_correct_rows']))
    if phase in ('select','select-calibrated'):
        arms=config.get('selection_arms',['retained','affine'])
        required.update(base + '/' + arm + '/' + n for arm in arms for n in ('head.npz', 'result.json'))
    if phase in ('export','export-calibrated'):
        selection=config.get('selection_stage','select')
        lock = load(confined(root, base + '/' + selection + '/selection-lock.json'))
        required.update((base + '/' + selection + '/selection-lock.json', lock['head']['path'], lock['result']['path']))
    return required


def identity(root, path, config, phase):
    if phase not in PHASES or config.get('schema_version') != 1 or config.get('threads') != 2:
        raise ValueError('Explicit crop expansion phase and CPU2 required')
    metadata = load(confined(root, config['parent_bundle'] + '/metadata.json'))
    parent_labels, labels = metadata['labels'], config['labels']
    if (metadata.get('architecture') != 'dinov2_vitb14_reg4' or labels[:len(parent_labels)] != parent_labels
            or len(parent_labels) != 16 or len(labels) != 24 or len(set(labels)) != 24
            or metadata.get('organ_head', {}).get('quality_gate_passed') is not False):
        raise ValueError('Exact adapted parent16, target24 and unchanged failed organ gate required')
    if (load(confined(root,config['legacy_labels']))['labels'] != labels[:20]
            or labels[20:] != ['apple','banana','cabbage','strawberry']):
        raise ValueError('The existing20 ID prefix and proposed4 appended IDs must remain fixed')
    if (config['selector']['macro_floor'] != .9336030172320189
            or config['selector']['max_recall_drop'] != .05 or len(config['selector']['field_labels']) != 15):
        raise ValueError('Explicit reviewed zero-drop749 and fixed15 field policy required')
    method=load(confined(root,config['method_review']))
    method_plan=load(confined(root,config['method_plan']))
    if (method.get('plan_sha256')!=config['inputs'].get(config['method_plan'])
            or config['selector']['field_labels']!=method_plan['selector_candidate']['labels']):
        raise ValueError('Fixed field label set must match the independently reviewed method plan')
    if (config['fit'] != {'epochs':20, 'batch_size':128, 'lr':.001, 'weight_decay':.0001,
                          'seed':42, 'label_smoothing':0., 'grad_clip':1.}):
        raise ValueError('The two crop head arms need the exact same reviewed budget')
    if phase != 'features':
        sampling_review=load(confined(root,config['sampling_review']))
        diagnostics=load(confined(root,config['sampling_diagnostics']))
        if (config.get('sampling_policy') != SAMPLING_POLICY
                or not has_accepted_reviewer(sampling_review)
                or sampling_review.get('decision') != 'approved_method_only_optionB'
                or diagnostics.get('independent_method_review',{}).get('sha256') != config['inputs'].get(config['sampling_review'])
                or diagnostics.get('input_manifest') != config['manifests']['train']):
            raise ValueError('Exact independently reviewed rolecell sampling B and diagnostic pins required')
    if phase in CALIBRATED_PHASES:
        calibration_review=load(confined(root,config['calibration_review']))
        if (config.get('calibration_policy') != CALIBRATION_POLICY
                or config.get('selection_arms') != ['retained-calibrated']
                or config.get('selection_stage') != 'select-calibrated'
                or not has_accepted_reviewer(calibration_review)
                or calibration_review.get('decision') != 'approved_method_only_single_posthoc_candidate'):
            raise ValueError('Only the independently reviewed single suffix-bias candidate is allowed')
    elif (config.get('selection_arms',['retained','affine']) != ['retained','affine']
            or config.get('selection_stage','select') != 'select'):
        raise ValueError('Original two-arm selection stays unchanged; use explicit calibrated phases')
    resource_phases=BASE_PHASES + ((phase,) if phase not in BASE_PHASES else ())
    if any(type(config['resources'].get(k)) not in (int,float) or not math.isfinite(config['resources'][k])
           or config['resources'][k] <= 0 for k in (*resource_phases,'max_rss_bytes')):
        raise ValueError('Explicit finite positive phase/RSS budgets required')
    inputs = {}
    for name, expected in config['inputs'].items():
        if sha(confined(root, name)) != expected:
            raise ValueError('Crop expansion pinned input changed: ' + name)
        inputs[name] = expected
    if not dependencies(root, config, phase) <= inputs.keys():
        raise ValueError('Every consumed phase artifact must be directly SHA-pinned')
    if metadata.get('weights_sha256') != inputs[config['parent_bundle'] + '/weights.pt']:
        raise ValueError('Parent metadata/checkpoint identity differs')
    rows = cohorts(root, config)
    archives={r['archive'] for part in rows.values() for r in part if r.get('archive')}
    if archives != set(config['archive_inputs']) or any(len(v)!=64 for v in config['archive_inputs'].values()):
        raise ValueError('Every actual ZIP must have one explicit expected container SHA')
    if any(not confined(root,name).is_file() for name in archives):
        raise ValueError('Declared crop ZIP source is missing')
    for name, spec in config['manifests'].items():
        if inputs[spec['path']] != spec['sha256']:
            raise ValueError('Manifest declaration/input SHA differs')
    field = [r for r in rows['new_val'] if r['source'] in config['field_sources']]
    for label in config['selector']['field_labels']:
        selected = [r for r in field if r['label'] == label]
        if len(selected) < 20 or len({r['group'] for r in selected}) < 10:
            raise ValueError('Predeclared field class support no longer matches')
    out = confined(root, config['output'])
    if not out.is_relative_to(root / 'artifacts/experiments'):
        raise ValueError('Crop expansion outputs must stay in isolated experiments')
    return {'scope':'crop_expansion_' + phase, 'phase':phase, 'config_sha256':sha(path),
        'code_sha256':{p:sha(root / p) for p in CODE}, 'input_sha256':inputs,
        'parent_weights_sha256':metadata['weights_sha256'], 'parent_labels':parent_labels, 'labels':labels,
        'counts':{k:len(v) for k,v in rows.items()}, 'sealed_test_images_forwarded':0,
        'versions':{p:version(p) for p in ('numpy','torch','torchvision','timm','Pillow')},
        'executable':str(Path(sys.executable).resolve())}


def crop_metrics(truth, predicted, classes, included):
    import numpy as np
    matrix = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    tp = matrix.diagonal().astype(float)
    support, positive = matrix.sum(1), matrix.sum(0)
    recall = np.divide(tp, support, out=np.zeros(classes), where=support > 0)
    f1 = np.divide(2*tp, support+positive, out=np.zeros(classes), where=support+positive > 0)
    return {'images':int(support.sum()), 'accuracy':float(tp.sum()/support.sum()),
            'macro_f1':float(f1[included].mean()), 'recall':recall.tolist(),
            'support':support.tolist(), 'f1':f1.tolist(), 'confusion_matrix':matrix.tolist()}


def evaluate(config, rows, data, logits, baseline):
    import numpy as np
    classes = len(config['labels'])
    n = len(rows['regression'])
    truth = data['val_y']
    predicted = logits.argmax(1)  # Always all24 columns, including new-class steals.
    old = crop_metrics(truth[:n], predicted[:n], classes, list(range(len(baseline['recall']))))
    field_rows = rows['new_val']
    mask = np.array([r['source'] in config['field_sources'] and r['label'] in config['selector']['field_labels'] for r in field_rows])
    labels = [config['labels'].index(label) for label in config['selector']['field_labels']]
    field = crop_metrics(truth[n:][mask], predicted[n:][mask], classes, labels)
    # Different equivalent rational F1 expressions may round one ulp apart.
    # 1e-12 is far below one image on749, and is not a retention relaxation.
    epsilon=1e-12
    eligible = (old['macro_f1']+epsilon >= config['selector']['macro_floor'] and old['accuracy']+epsilon >= baseline['accuracy']
                and all(a+epsilon >= b-config['selector']['max_recall_drop'] for a,b in zip(old['recall'],baseline['recall'])))
    return {'old_regression':old, 'field':field, 'eligible':bool(eligible),
            'selection_score':field['macro_f1'] if eligible else 0.,
            'new_val_missing_labels':[label for label in config['labels'] if label not in {r['label'] for r in field_rows}],
            'field_low_support':{label:sum(r['label']==label and r['source'] in config['field_sources'] for r in field_rows)
                                 for label in config['labels'] if label not in config['selector']['field_labels']}}


def sampling(config, train):
    """Reviewed B: preserve class/role mass, pool sources before group damping."""
    from ml.agrivision_ml.sampling import damp_group_weights
    rows = [dict(r, role='field' if r['source'] in config['field_sources'] else 'baseline') for r in train]
    cells=defaultdict(list)
    for r in rows:
        cells[r['label'],r['role']].append(r)
    available={label:{role for crop,role in cells if crop==label} for label in config['labels']}
    weights=[1/(len(available)*len(available[r['label']])*len(cells[r['label'],r['role']])) for r in rows]
    weights,damping=damp_group_weights(rows,weights,power=.5,max_ratio=4,cell_fields=('label','role'))
    sources=defaultdict(list)
    for r,w in zip(rows,weights):sources[r['label'],r['role'],r['source']].append(w)
    return weights, {'policy':SAMPLING_POLICY,'available_roles':{l:sorted(v) for l,v in available.items()},
        'field_only_classes':[l for l,v in available.items() if v=={'field'}],
        'field_only_mass':1., 'dual_role_field_mass':.5, 'group_damping':damping,
        'source_mass':[{'label':label,'role':role,'source':source,'images':len(values),
                        'mass':sum(values),'min_row_weight':min(values),'max_row_weight':max(values),
                        'expected_draws_per_epoch':len(rows)*sum(values)}
                       for (label,role,source),values in sorted(sources.items())],
        'expected_counts_are_observed':False,
        'rule':'Equal class and available role mass; pooled rolecell group damping. Source is provenance without quotas. Existing shared fitter makes N replacement draws/epoch; actual draws are recorded in its history.'}


def cache(root, config, rows):
    import numpy as np
    base=confined(root,config['output'])/'features'
    receipt=load(base/'receipt.json')
    provenance=receipt['source_identity']
    if (receipt['parent_weights_sha256'] != config['inputs'][config['parent_bundle']+'/weights.pt']
            or provenance.get('parent_metadata_sha256') != config['inputs'][config['parent_bundle']+'/metadata.json']
            or provenance.get('target_labels') != config['labels']
            or provenance.get('feature_normalization') != 'raw_final_affine_input'
            or provenance.get('parent_tensors_unchanged') is not True):
        raise ValueError('Cached parent coordinates changed')
    for name,spec in config['manifests'].items():
        if receipt['manifest_sha256'][name] != spec['sha256']:
            raise ValueError('Feature cache membership changed')
    if sha(base/'features.npz') != receipt['features_sha256']:
        raise ValueError('Feature cache bytes changed')
    with np.load(base/'features.npz',allow_pickle=False) as state:
        expected={'parent_weight','parent_bias'}|{split+suffix for split in ('train','val')
                    for suffix in ('_x','_y','_parent_logits','_row_id')}
        if set(state.files)!=expected:raise ValueError('Unexpected/held-test feature arrays in known cache')
        data={k:state[k] for k in state.files}
    for split,selected in [('train',rows['train']),('val',rows['regression']+rows['new_val'])]:
        if not np.array_equal(data[split+'_row_id'],[row_id(r) for r in selected]):
            raise ValueError('Cached row/member/ROI order changed')
        if not np.array_equal(data[split+'_y'],[config['labels'].index(r['label']) for r in selected]):
            raise ValueError('Cached target24 coordinates changed')
        if not np.allclose(data[split+'_x']@data['parent_weight'].T+data['parent_bias'],data[split+'_parent_logits'],rtol=1e-4,atol=1e-4):
            raise ValueError('Raw cached axes no longer reproduce actual parent logits')
    baseline=load(base/'parent-baseline.json');n=len(rows['regression']);p=len(data['parent_bias'])
    measured=crop_metrics(data['val_y'][:n],data['val_parent_logits'][:n].argmax(1),p,list(range(p)))
    if baseline!=measured:raise ValueError('Pinned actual parent regression numbers changed')
    return data,baseline,receipt


def array_sha256(values):
    import numpy as np
    array=np.ascontiguousarray(values)
    header=json.dumps([str(array.dtype),list(array.shape)],separators=(',',':')).encode()
    return hashlib.sha256(header+b'\0'+array.tobytes()).hexdigest()


def parent_correct_record(config, rows, data):
    import numpy as np
    n=len(rows['regression']);parent=len(data['parent_bias'])
    predictions=data['val_parent_logits'][:n].argmax(1)
    correct=np.flatnonzero(predictions==data['val_y'][:n]).tolist()
    if not correct:raise ValueError('The fixed parent-correct regression set is empty')
    return {'scope':'fixed_parent_correct_known_regression_before_suffix_calibration',
        'parent_weights_sha256':config['inputs'][config['parent_bundle']+'/weights.pt'],
        'feature_cache_sha256':config['inputs'][config['output']+'/features/features.npz'],
        'regression_manifest_sha256':config['manifests']['regression']['sha256'],
        'parent_baseline_sha256':config['inputs'][config['output']+'/features/parent-baseline.json'],
        'regression_images':n,'parent_labels':config['labels'][:parent],'parent_correct_count':len(correct),
        'parent_regression_logits_sha256':array_sha256(data['val_parent_logits'][:n]),
        'members':[{'index':i,'row_identity':row_id(rows['regression'][i]),
                    'parent_predicted_label':config['labels'][int(predictions[i])]} for i in correct],
        'selection_or_calibration_used_final':False}


def calibrate_suffix_logits(raw_logits, protected_indices, *, prefix=16, epsilon=.001):
    import numpy as np
    raw=np.asarray(raw_logits,dtype=np.float64)
    indices=np.asarray(protected_indices)
    if (raw.ndim!=2 or raw.shape[1]!=prefix+8 or not np.isfinite(raw).all()
            or indices.ndim!=1 or not len(indices) or indices.dtype.kind not in 'iu'
            or len(np.unique(indices))!=len(indices) or indices.min()<0 or indices.max()>=len(raw)
            or epsilon!=.001):
        raise ValueError('Finite full24 logits, fixed parent-correct rows and epsilon.001 required')
    gap=float((raw[indices,prefix:].max(1)-raw[indices,:prefix].max(1)).max())
    delta=max(0.,gap)+epsilon
    calibrated=raw.copy();calibrated[:,prefix:]-=delta
    return delta,calibrated


def extract(root,config,rows,output,current,guard):
    import numpy as np
    from ml.agrivision_ml.linear_probe import encode_parent_bundle
    selected=rows['train']+rows['regression']+rows['new_val']
    for archive,expected in config['archive_inputs'].items():
        guard()
        if sha(confined(root,archive))!=expected:
            raise ValueError('Actual archive changed before approved feature export')
    encoded=encode_parent_bundle(confined(root,config['parent_bundle']),root,selected,config['labels'],
        device='cuda',batch_size=8,deadline=time.monotonic()+config['resources']['features']-10,
        cuda_limits=(4831838208,5368709120,536870912))
    data={'parent_weight':encoded['parent_weight'],'parent_bias':encoded['parent_bias']}
    n=len(rows['train'])
    for split,interval,part in [('train',slice(0,n),rows['train']),('val',slice(n,None),rows['regression']+rows['new_val'])]:
        data.update({split+'_x':encoded['x'][interval],split+'_y':encoded['y'][interval],
            split+'_parent_logits':encoded['parent_logits'][interval],split+'_row_id':np.array([row_id(r) for r in part])})
    k=len(rows['regression']);p=len(encoded['identity']['parent_labels'])
    baseline=crop_metrics(data['val_y'][:k],data['val_parent_logits'][:k].argmax(1),p,list(range(p)))
    if abs(baseline['macro_f1']-config['selector']['macro_floor'])>1e-10:
        raise ValueError('Actual parent749 baseline differs; pin diagnosis before fitting')
    with (output/'features.npz').open('xb') as stream:np.savez_compressed(stream,**data)
    write(output/'parent-baseline.json',baseline)
    write(output/'receipt.json',{'parent_weights_sha256':current['parent_weights_sha256'],
        'manifest_sha256':{k:v['sha256'] for k,v in config['manifests'].items()},
        'features_sha256':sha(output/'features.npz'),'source_identity':encoded['identity'],'execution_identity':current})


def fit(root,config,rows,output,phase,guard):
    import numpy as np
    import torch
    from ml.agrivision_ml.head_adaptation import fit_head
    torch.set_num_threads(2)
    data,baseline,receipt=cache(root,config,rows)
    parent=len(receipt['source_identity']['parent_labels'])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        head=torch.nn.Linear(data['train_x'].shape[1],len(config['labels']))
    w,b=head.weight.detach().numpy().copy(),head.bias.detach().numpy().copy()
    w[:parent],b[:parent]=data['parent_weight'],data['parent_bias']
    weights,policy=sampling(config,rows['train'])
    calibrated=phase=='retained-calibrated';calibration_history=[];protected=[]
    if calibrated:
        fixed=load(confined(root,config['parent_correct_rows']))
        if fixed!=parent_correct_record(config,rows,data):
            raise ValueError('Fixed parent-correct membership or source changed')
        protected=[member['index'] for member in fixed['members']]
    def score(logits):
        guard()
        if calibrated:
            delta,adjusted=calibrate_suffix_logits(logits,protected,prefix=parent)
            selection=evaluate(config,rows,data,adjusted,baseline)
            calibration_history.append({'epoch':len(calibration_history),'delta':delta,
                'raw_logits_sha256':array_sha256(logits),'calibrated_logits_sha256':array_sha256(adjusted),
                'calibrated_prediction_sha256':array_sha256(adjusted.argmax(1)),
                'selection':selection})
            return selection['selection_score']
        return evaluate(config,rows,data,logits,baseline)['selection_score']
    result=fit_head(data['train_x'],data['train_y'],data['val_x'],data['val_y'],w,b,
        method='affine_ce',frozen_prefix=parent if phase in ('retained','retained-calibrated') else 0,sample_weights=weights,
        score_fn=score,labels=config['labels'],deadline=time.monotonic()+config['resources'][phase]-10,**config['fit'])
    weight,bias=result.pop('weight'),result.pop('bias')
    calibration={}
    if calibrated:
        if len(calibration_history)!=config['fit']['epochs']+1 or result['epochs_completed']!=config['fit']['epochs']:
            raise ValueError('Posthoc calibration requires every original full epoch')
        best=calibration_history[result['best_epoch']]
        raw=data['val_x']@weight.T+bias
        delta,adjusted=calibrate_suffix_logits(raw,protected,prefix=parent)
        if (array_sha256(raw)!=best['raw_logits_sha256'] or delta!=best['delta']
                or array_sha256(adjusted)!=best['calibrated_logits_sha256']):
            raise ValueError('Returned raw best head does not match its epoch/delta/logits')
        for actual,expected in ((weight[:parent],data['parent_weight']),(bias[:parent],data['parent_bias'])):
            if not np.array_equal(np.asarray(actual,dtype=np.float32).view(np.uint8),expected.view(np.uint8)):
                raise ValueError('Posthoc calibration changed the protected prefix')
        with (output/'raw-head.npz').open('xb') as stream:np.savez_compressed(stream,weight=weight,bias=bias)
        bias=bias.copy();bias[parent:]-=delta
        # Store exactly the FP32 values that registered standard export uses.
        weight=weight.astype(np.float32).astype(np.float64);bias=bias.astype(np.float32).astype(np.float64)
        stored=data['val_x']@weight.T+bias
        if array_sha256(stored.argmax(1))!=best['calibrated_prediction_sha256']:
            raise ValueError('FP32 stored affine head changed calibrated predictions')
        calibration={'policy':config['calibration_policy'],'delta':delta,'selected_epoch':result['best_epoch'],
            'parent_correct_rows_sha256':config['inputs'][config['parent_correct_rows']],
            'raw_head_sha256':sha(output/'raw-head.npz'),'raw_shared_validation':result.pop('validation'),
            'callback_history':calibration_history,'standard_export_dtype':'float32',
            'seen_regression_calibration_not_independent_retention':True}
    validation=evaluate(config,rows,data,data['val_x']@weight.T+bias,baseline)
    if calibrated and validation!=best['selection']:
        raise ValueError('Stored calibrated head metrics differ from its selected callback')
    with (output/'head.npz').open('xb') as stream:np.savez_compressed(stream,weight=weight,bias=bias)
    write(output/'result.json',{**result,'arm':phase,'selection':validation,'sampling':policy,
        'head_sha256':sha(output/'head.npz'),'feature_cache_sha256':config['inputs'][config['output']+'/features/features.npz'],
        'status':('initial_only_no_trained_expansion' if calibrated and result['best_epoch']==0 else
                  'eligible_calibrated_development_head' if calibrated and validation['eligible'] else
                  'eligible_development_head' if validation['eligible'] else 'no_eligible_candidate'),
        **({'suffix_bias_calibration':calibration,'trained_epoch_selected':result['best_epoch']>0,
            'full24_field_success_claim':False} if calibrated else {}),
        'standard_bundle_exported':False,'deployment_promotion':False})


def select(root,config,output):
    base=confined(root,config['output'])
    arms=config.get('selection_arms',['retained','affine'])
    candidates=[(arm,load(base/arm/'result.json')) for arm in arms]
    for arm,result in candidates:
        if (result['arm']!=arm or result['labels']!=config['labels']
                or result['head_sha256']!=sha(base/arm/'head.npz')
                or result['feature_cache_sha256']!=config['inputs'][config['output']+'/features/features.npz']):
            raise ValueError('Head selection artifacts do not share the approved axes')
        if arm=='retained-calibrated':
            calibration=result.get('suffix_bias_calibration',{})
            if (calibration.get('policy')!=config['calibration_policy']
                    or calibration.get('parent_correct_rows_sha256')!=config['inputs'][config['parent_correct_rows']]
                    or calibration.get('selected_epoch')!=result['best_epoch']):
                raise ValueError('Calibrated head selection provenance differs')
    eligible=[(arm,r) for arm,r in candidates if r['selection']['eligible']
              and (arm!='retained-calibrated' or r.get('trained_epoch_selected') is True)]
    if not eligible:
        write(output/'result.json',{'status':'no_eligible_candidate','selected_arm':None,'deployment_promotion':False})
        return
    arm,result=max(eligible,key=lambda item:item[1]['selection']['field']['macro_f1'])
    head=base/arm/'head.npz';record=base/arm/'result.json'
    write(output/'selection-lock.json',{'selected_arm':arm,'head':{'path':head.relative_to(root).as_posix(),'sha256':sha(head)},
        'result':{'path':record.relative_to(root).as_posix(),'sha256':sha(record)},
        'parent_weights_sha256':config['inputs'][config['parent_bundle']+'/weights.pt'],
        'labels':config['labels'],'selector':config['selector'],'final_test_used_for_selection':False})


def export(root,config,output):
    import numpy as np
    import torch
    from ml.agrivision_ml.inference import Predictor
    parent=confined(root,config['parent_bundle']);base=confined(root,config['output'])
    selection_stage=config.get('selection_stage','select')
    lock=load(base/selection_stage/'selection-lock.json')
    if lock['parent_weights_sha256']!=config['inputs'][config['parent_bundle']+'/weights.pt'] or lock['labels']!=config['labels']:
        raise ValueError('Locked crop head parent/class coordinates differ')
    for key in ('head','result'):
        if sha(confined(root,lock[key]['path']))!=lock[key]['sha256']:raise ValueError('Locked crop artifact changed')
    selected_result=load(confined(root,lock['result']['path']))
    if (not selected_result['selection']['eligible']
            or (lock['selected_arm']=='retained-calibrated' and selected_result.get('trained_epoch_selected') is not True)):
        raise ValueError('Cannot export an ineligible initial or last head')
    original=load(parent/'metadata.json')
    state=torch.load(parent/'weights.pt',map_location='cpu',weights_only=True,mmap=True)
    with np.load(confined(root,lock['head']['path']),allow_pickle=False) as values:
        w,b=values['weight'],values['bias']
    if w.shape!=(len(config['labels']),state['head.weight'].shape[1]) or b.shape!=(len(config['labels']),):
        raise ValueError('Expanded affine head shape differs')
    candidate=dict(state);candidate['head.weight']=torch.tensor(w,dtype=state['head.weight'].dtype)
    candidate['head.bias']=torch.tensor(b,dtype=state['head.bias'].dtype)
    def same(left,right):return torch.equal(left.contiguous().view(torch.uint8),right.contiguous().view(torch.uint8))
    if lock['selected_arm'] in {'retained','retained-calibrated'} and (not same(candidate['head.weight'][:len(original['labels'])],state['head.weight'])
                                            or not same(candidate['head.bias'][:len(original['labels'])],state['head.bias'])):
        raise ValueError('Retained prefix changed during export casting')
    pending=output/'bundle-pending';pending.mkdir()
    torch.save(candidate,pending/'weights.pt')
    metadata={k:v for k,v in original.items() if k not in {'ood','ood_attachment','validation','calibration'}}
    metadata.update(labels=config['labels'],label_names={l:original.get('label_names',{}).get(l,l) for l in config['labels']},
        weights_sha256=sha(pending/'weights.pt'),development_only=True,experimental=True,validated=False,
        field_verified=False,development_ready=False,quality_gate_passed=False,release_stage='development_shadow_nonrouting',
        parent_bundle={'path':config['parent_bundle'],'weights_sha256':lock['parent_weights_sha256']},
        version=config['run_id']+'-'+lock['selected_arm'],method='frozen_parent_crop_expansion_affine',
        manifest_sha256=config['manifests']['train']['sha256'],
        validation_manifests={k:config['manifests'][k] for k in ('regression','new_val')},
        training_config={'fit':config['fit'],'selector':config['selector'],'selected_arm':lock['selected_arm']},
        rejection_calibrated=False,
        calibration_status='parent_crop_gate_reference_only_not_calibrated_for24',
        expansion_selection={'path':config['output']+'/'+selection_stage+'/selection-lock.json','sha256':sha(base/selection_stage/'selection-lock.json')})
    if lock['selected_arm']=='retained-calibrated':
        calibration=selected_result['suffix_bias_calibration']
        metadata['suffix_bias_calibration']={k:calibration[k] for k in
            ('policy','delta','selected_epoch','parent_correct_rows_sha256','raw_head_sha256','standard_export_dtype',
             'seen_regression_calibration_not_independent_retention')}
        # Parent16 acceptance/final reports do not validate this expanded head.
        for key in ('internal_acceptance_passed','preview_release','test_report','source_development_only'):
            metadata.pop(key,None)
        counts=dict.fromkeys(config['labels'],0)
        with confined(root,config['manifests']['train']['path']).open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):counts[row['label']]+=1
        metadata.update(train_counts=counts,augmentation='none')
        metadata['parent_bundle']['metadata_sha256']=sha(parent/'metadata.json')
        potato=config['labels'].index('potato');field=selected_result['selection']['field']
        metadata['limitations']=[
            'Known749 was used for suffix-bias calibration and selection; retention is seen development evidence.',
            'Field selection covers only the15 predeclared supported crops; no full24 field success claim.',
            'Potato field recall: '+str(field['confusion_matrix'][potato][potato])+'/'+str(field['support'][potato])+'.',
            'Okra has legacy training only and no new validation/test/field coverage.',
            'Original three-class organ head remains unvalidated; raw nonleaf failure evidence is unchanged.',
            'No24-class confidence/OOD calibration or product activation has been performed.']
    write(pending/'metadata.json',metadata)
    restored=Predictor(pending,'cpu')
    saved=restored.model.state_dict()
    if set(saved)!=set(candidate) or any(not same(saved[k],v) for k,v in candidate.items()):
        raise ValueError('Strict registered24 reload changed a tensor')
    if any(not same(state[k],saved[k]) for k in state if k not in {'head.weight','head.bias'}):
        raise ValueError('Backbone or organ tensor changed')
    if metadata.get('organ_head')!=original.get('organ_head'):
        raise ValueError('Organ flags or feature coordinates changed')
    target=output/'bundle';pending.rename(target)
    write(output/'result.json',{'bundle':target.relative_to(root).as_posix(),'weights_sha256':metadata['weights_sha256'],
        'metadata_sha256':sha(target/'metadata.json'),'changed_keys':['head.weight','head.bias'],
        'organ_metadata_unchanged':True,'strict_registered_load':True,'selected_arm':lock['selected_arm'],
        'field_verified':False,'deployment_promotion':False})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--phase',choices=PHASES,required=True)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--approval',type=Path)
    args=parser.parse_args();path=confined(ROOT,str(args.config));config=load(path)
    if not args.execute:
        print(json.dumps(identity(ROOT,path,config,args.phase),indent=2));return
    receipt=confined(ROOT,config['process_receipt'])
    if not receipt.is_relative_to(ROOT/'docs/local') or receipt.suffix!='.json':raise ValueError('Fresh docs/local process receipt required')
    receipt.parent.mkdir(parents=True,exist_ok=True);started=time.monotonic()
    write(receipt,{'worker_pid':os.getpid(),'status':'preflight','phase':args.phase})
    try:
        current=identity(ROOT,path,config,args.phase);approval=load(confined(ROOT,str(args.approval))) if args.approval else {}
        if (not has_accepted_reviewer(approval) or approval.get('conditions_satisfied') is not True
                or approval.get('decision') not in {'approved','conditionally_approved'} or approval.get('identity')!=current):
            raise PermissionError('Exact independent M2 phase approval required')
        output=confined(ROOT,config['output'])/args.phase
        if output.exists():raise FileExistsError('No overwrite or silent M2 restart')
        history=ROOT/'artifacts/history.zip'
        if history.is_file():
            with zipfile.ZipFile(history) as z:
                prefix=output.relative_to(ROOT).as_posix()
                if any(n.rstrip('/')==prefix or n.startswith(prefix+'/') for n in z.namelist()):raise FileExistsError('Archived M2 name reused')
        output.mkdir(parents=True)
        write(output/'identity.json',current);write(output/'approval.json',approval)
        with zipfile.ZipFile(output/'source.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
            for name,expected in {**current['code_sha256'],path.relative_to(ROOT).as_posix():current['config_sha256']}.items():
                content=(ROOT/name).read_bytes()
                if hashlib.sha256(content).hexdigest()!=expected:raise ValueError('M2 source drift after approval')
                z.writestr(name,content)
        os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
        from scripts.audit_training_overlap import peak_resident_bytes
        def guard():
            if time.monotonic()-started>config['resources'][args.phase]:raise TimeoutError('M2 phase budget exceeded')
            if peak_resident_bytes()>config['resources']['max_rss_bytes']:raise MemoryError('M2 RSS limit exceeded')
        rows=cohorts(ROOT,config)
        if args.phase=='features':extract(ROOT,config,rows,output,current,guard)
        elif args.phase in {'affine','retained','retained-calibrated'}:fit(ROOT,config,rows,output,args.phase,guard)
        elif args.phase in {'select','select-calibrated'}:select(ROOT,config,output)
        else:export(ROOT,config,output)
        guard()
        receipt.write_text(json.dumps({'worker_pid':os.getpid(),'status':'complete','phase':args.phase,
            'elapsed_seconds':time.monotonic()-started,'peak_rss_bytes':peak_resident_bytes(),'deployment_promotion':False})+'\n',encoding='utf-8')
    except BaseException as error:
        receipt.write_text(json.dumps({'worker_pid':os.getpid(),'status':'failed','phase':args.phase,
            'error':type(error).__name__+': '+str(error)})+'\n',encoding='utf-8');raise


if __name__=='__main__':
    main()

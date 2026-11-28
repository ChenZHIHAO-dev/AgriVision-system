"""Compose a full16 multi-cohort audit from cached logits, then export a new preview copy.
No image decoding, model loading or forward pass occurs in this script.
"""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np
import torch
sys.path.insert(0,str(Path.cwd()))
from final_identity import assert_calibration_locked,assert_active_locked
from ml.agrivision_ml.internal_preview import audit_expansion_holdout,require_complete_label_report,export_preview
from ml.agrivision_ml.evaluate import require_activation_metrics
from ml.agrivision_ml.train import metrics
base=Path('artifacts/experiments/crop-expansion/round2')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
 if not(base/'final-queue-execution.json').exists():raise RuntimeError('Final reports have not completed')
 queue=read(base/'final-queue-execution.json')
 if len(queue)!=6 or any(r['exit_code']for r in queue):raise RuntimeError('A final reporting stage failed')
 selection=assert_calibration_locked(base);assert_active_locked(base)
 candidate=selection['selected_by_development_val_only'];source=base/candidate/'bundle'
 cohort_lock=read(base/'final-cohorts-lock.json');root_lock=read(base/'root-v2-cohort-lock.json')
 named={'old14-regression':Path(cohort_lock['report_arguments']['--frozen']),'root-v2':Path(root_lock['manifest'])}
 metadata,heldout,identity=audit_expansion_holdout(source,Path(cohort_lock['report_arguments']['--manifest']),named)
 labels=metadata['labels'];all_targets=[];all_logits=[];all_paths=[];cached=[];cohorts={};offset=0
 for name,suffix in [('old14-regression','frozen-779'),('root-v2','root-challenge-v2')]:
  cache=base/candidate/('logits-'+suffix+'.npz');cache_identity=read(base/candidate/('logits-'+suffix+'.identity.json'))
  if cache_identity['weights_sha256']!=identity['source_weights_sha256']:raise RuntimeError('Cached forward belongs to another model')
  with np.load(cache,allow_pickle=False)as arrays:
   if arrays['labels'].tolist()!=labels:raise RuntimeError('Cached class order differs')
   target=arrays['targets'];logits=arrays['logits'];paths=arrays['paths'].tolist()
  if logits.shape!=(len(target),16)or not np.isfinite(logits).all():raise RuntimeError('Invalid cached16-class logits')
  cohort_rows=heldout[offset:offset+len(target)]
  if [r['path']for r in cohort_rows]!=paths or [r['label']for r in cohort_rows]!=[labels[int(t)]for t in target]:raise RuntimeError('Cached predictions differ from audited final rows')
  all_targets.append(target);all_logits.append(logits);all_paths.extend(paths);cohorts[name]={'offset':offset,'images':len(target),'cached_npz_sha256':digest(cache),'manifest_sha256':identity['final_cohorts'][name]['manifest_sha256']};cached.append(str(cache));offset+=len(target)
 if offset!=len(heldout):raise RuntimeError('Cached rows do not cover audited final cohorts')
 targets=np.concatenate(all_targets);raw=np.concatenate(all_logits);predicted=raw.argmax(1)
 matrix=np.zeros((16,16),dtype=np.int64)
 for truth,pred in zip(targets,predicted):matrix[int(truth),int(pred)]+=1
 result=metrics(matrix)
 torch.set_num_threads(2)
 probabilities=(torch.from_numpy(raw).float()/float(metadata['temperature'])).softmax(1);values,indices=probabilities.topk(2,dim=1)
 predictions=[]
 for row,truth,top,idx in zip(heldout,targets.tolist(),values.tolist(),indices.tolist()):
  if int(idx[0])!=int(predicted[len(predictions)]):raise RuntimeError('Calibrated and raw argmax differ')
  margin=top[0]-top[1];predictions.append({'path':row['path'],'sha256':row['sha256'],'group':row['group'],'true':labels[truth],'predicted':labels[idx[0]],'correct':idx[0]==truth,'confidence':top[0],'margin':margin,'accepted':top[0]>=metadata['threshold']and margin>=metadata['margin'],'scores':json.dumps(dict(zip(labels,probabilities[len(predictions)].tolist())))})
 accepted=[r for r in predictions if r['accepted']]
 old_matrix=np.zeros((16,16),dtype=np.int64)
 for truth,pred in zip(all_targets[0],all_logits[0].argmax(1)):old_matrix[int(truth),int(pred)]+=1
 old=metrics(old_matrix);old_present=float(np.asarray(old['f1'])[:14].mean());baseline=read('artifacts/models/crop-identification/evaluation-holdout.json');old_correct=int(np.trace(old_matrix))
 no_regression={'correct':old_correct,'images':779,'required_correct':734,'correct_floor_passed':old_correct>=734,'accuracy':old['accuracy'],'baseline_accuracy':baseline['accuracy'],'present_class_macro_f1':old_present,'baseline_14class_macro_f1':baseline['macro_f1'],'macro_non_regression_passed':old_present>=baseline['macro_f1'],'note':'This is the same previously observed779 regression cohort; present-old14 Macro-F1 is reported separately and never substituted for full16 acceptance Macro-F1.'}
 selective=read(base/'selective-metrics.json')['candidates'][candidate]['cohorts'];plant=selective['new-source-challenge']['by_domain']['plant'];stress=read(base/'unsupported-stress/summary.json')['models'][candidate]['overall']
 limitations=('仅管理员辅助内测。新增类别证据主要来自真实可见根图：胡萝卜54/54、白/浅皮萝卜26/28；根v2为来源站官方1024缩放真照片，非原文件字节SHA1验收。旧14原779回归738/779。另行株体/叶部混合来源791图仅482/791（60.94%）；其中745是原作者GT框+上下文ROI，只验证已定位ROI分类，不代表自动检测或完整手机照片端到端。孟加拉田间原图26/46，不能声称河南田间、任意摘叶、品种或根菜病害已验证。未知4类400图固定门限误接受1/400不构成一般未知作物保证。5种既有病害catalog不增加根菜病害模型。')
 result.update(labels=labels,source_identity=identity,images=len(heldout),evaluation_scope='label_expansion_multicohort_old14_regression_plus_true_roots_not_field_accuracy',field_verified=False,acceptance_rule={'accuracy':.90,'macro_f1':.90,'min_images_per_class':20,'min_recall_per_class':.6},fixed_rejection_settings={k:metadata[k]for k in ['temperature','threshold','margin']},selective={'accepted':len(accepted),'correct':sum(r['correct']for r in accepted),'coverage':len(accepted)/len(heldout),'accuracy':sum(r['correct']for r in accepted)/len(accepted)if accepted else None},old14_regression=no_regression,cohort_provenance=cohorts,cached_forward_files=cached,additional_forward_passes=0,limitations=limitations,diagnostics_outside_acceptance={'plant791':plant,'unsupported400':stress},high_confidence_errors_0_9=sum(not r['correct']and r['confidence']>=.9 for r in predictions),code_sha256={'compose_preview_audit.py':digest(__file__),'internal_preview.py':digest('ml/agrivision_ml/internal_preview.py')})
 require_complete_label_report(metadata,result);require_activation_metrics(result)
 if not no_regression['correct_floor_passed']:raise RuntimeError('User old14 correct-count floor failed; no export')
 if not no_regression['macro_non_regression_passed']:raise RuntimeError('Old14 GT-present Macro-F1 decreased; hold for root review, no export')
 result['internal_acceptance_passed']=True
 report=base/'preview-audit';report.mkdir(exist_ok=True)
 dump(report/'evaluation.json',result)
 with(report/'predictions.csv').open('w',encoding='utf-8-sig',newline='')as stream:
  writer=csv.DictWriter(stream,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
 output=base/'internal-preview'
 exported=export_preview(source,output,result,report/'evaluation.json')
 # This is the new preview copy only. The calibrated source metadata remains
 # byte-identical to its fixed receipt. Keep the copy's release record in sync.
 exported['limitations']=limitations;exported['preview_release']['limitations']=limitations
 dump(output/'release-record.json',exported['preview_release']);dump(output/'metadata.json',exported)
 assert_calibration_locked(base);assert_active_locked(base)
 hashes={name:{'bytes':(output/name).stat().st_size,'sha256':digest(output/name)}for name in ['weights.pt','metadata.json','evaluation-holdout.json','release-record.json']}
 receipt={'source':str(source),'source_metadata_sha256':identity['source_metadata_sha256'],'output':str(output),'report_sha256':digest(report/'evaluation.json'),'files':hashes,'full16_accuracy':result['accuracy'],'full16_macro_f1':result['macro_f1'],'old14_regression':no_regression,'root_v2':read(base/candidate/'evaluation-root-challenge-v2.json')['accuracy'],'additional_forward_passes':0,'source_and_active14_unchanged':True}
 dump(base/'internal-preview-export.json',receipt);print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()

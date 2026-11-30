"""Independent val-informed ResNet50-FPN-v2 carrot candidate; A and final test stay untouched."""
import argparse,copy,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageOps
from torch.utils.data import DataLoader,Dataset
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_tensor
from torchvision.ops.misc import FrozenBatchNorm2d
from detection_metrics import coco_metrics,operating_point,select_threshold
ROOT=Path(__file__).resolve().parents[2]
PREPARED=ROOT/'data/carrot/optima-detection/prepared'
OUT=ROOT/'artifacts/experiments/carrot-disease/optima-resnet50-v2-detector'
PRETRAINED=ROOT/'artifacts/pretrained/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth'
RECIPE={'architecture':'fasterrcnn_resnet50_fpn_v2','task':'disease_detection','labels':['carrot_alternaria_leaf_blight'],'seed':20261128,'min_size':960,'max_size':1280,'max_detections':50,'nms_iou_threshold':.5,'minimum_model_score':.001,'epochs':20,'patience':5,'batch_size':2,'gradient_accumulation_steps':1,'effective_batch_size':2,'throughput_choice':'batch2 selected by TRAIN-only memory/speed probes before recipe lock, no validation or final score used','optimizer':'SGD','learning_rate':.0025,'momentum':.9,'weight_decay':.0005,'lr_steps':[10,16],'lr_gamma':.1,'first_epoch_warmup_start_factor':.1,'trainable_backbone_layers':5,'rpn_pre_nms_top_n_test':1000,'rpn_post_nms_top_n_test':1000,'rpn_score_thresh':0.0,'candidate_role':'val-informed stronger architecture and resolution; A results preserved; same final date remains unseen','normalization':'frozen_batch_norm','augmentation':'independent horizontal flip p=.5; no crops, no synthetic disease photos','checkpoint_selection':'maximum full-date validation COCO AP50; earliest epoch on exact tie','threshold_selection':'validation grid .05:.01:.99; P>=.80 and TP>=20; maximize recall then precision then threshold; no eligible threshold blocks promotion','test_gate':{'AP50':.5,'AP50_95':.25,'precision':.8,'recall':.5},'split_dates':{'train':'2021-11-04','val':'2021-09-24','test':'2021-09-02'},'precision_matching_iou':.5,'coco_max_dets':[1,10,100],'amp':True,'test_policy':'one forward pass only after checkpoint and operating point are frozen; no post-test changes','deployment_policy':'experimental only unless fixed final detection gate passes; no healthy diagnosis or pathogen differentiation'}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2),encoding='utf-8')
def collate(batch):return tuple(zip(*batch))
class Frames(Dataset):
 def __init__(self,rows,augment=False):self.rows=rows;self.augment=augment
 def __len__(self):return len(self.rows)
 def __getitem__(self,index):
  r=self.rows[index]
  with Image.open(ROOT/'data'/r['path'])as source:im=source.convert('RGB')
  boxes=torch.tensor(r['boxes_xyxy'],dtype=torch.float32)
  if self.augment and random.random()<.5:
   im=ImageOps.mirror(im);boxes[:,[0,2]]=r['width']-boxes[:,[2,0]]
  target={'boxes':boxes,'labels':torch.ones(len(boxes),dtype=torch.int64),'image_id':torch.tensor(r['id']),'area':(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]),'iscrowd':torch.zeros(len(boxes),dtype=torch.int64)}
  return to_tensor(im),target

def freeze_batch_norm(module):
 for name,child in list(module.named_children()):
  if isinstance(child,torch.nn.BatchNorm2d):setattr(module,name,FrozenBatchNorm2d(child.num_features,eps=child.eps))
  else:freeze_batch_norm(child)

def model():
 m=fasterrcnn_resnet50_fpn_v2(weights=None,weights_backbone=None,min_size=960,max_size=1280,box_detections_per_img=50,box_score_thresh=.001,box_nms_thresh=.5)
 freeze_batch_norm(m)
 m.load_state_dict(torch.load(PRETRAINED,map_location='cpu',weights_only=True),strict=True)
 m.roi_heads.box_predictor=FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features,2)
 return m

@torch.inference_mode()
def predict(m,rows,device):
 m.eval();predictions=[]
 for images,targets in DataLoader(Frames(rows),batch_size=1,shuffle=False,num_workers=0,collate_fn=collate):
  outputs=m([x.to(device)for x in images])
  for target,pred in zip(targets,outputs,strict=True):predictions.append({'image_id':int(target['image_id']),'boxes':pred['boxes'].cpu().tolist(),'scores':pred['scores'].cpu().tolist(),'labels':pred['labels'].cpu().tolist()})
 return predictions

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['preflight','lock','train','final'],required=True);args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 manifest=PREPARED/'manifest.json';rows=json.loads(manifest.read_text(encoding='utf-8'));recipe={**RECIPE,'manifest_sha256':sha(manifest),'prepared_report_sha256':sha(PREPARED/'report.json'),'source_qc_sha256':sha(ROOT/'data/carrot/qc/preprediction-source-qc.json'),'coco_ground_truth_sha256':{split:sha(PREPARED/('coco-'+split+'.json'))for split in ['train','val','test']},'pretrained_sha256':sha(PRETRAINED),'pretrained_url':'https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth','torch':torch.__version__,'torchvision':'0.22.1','pycocotools':'2.0.10','runtime_detector_sha256':sha(ROOT/'ml/agrivision_ml/detection.py'),'training_script_sha256':sha(Path(__file__)),'metrics_script_sha256':sha(Path(__file__).with_name('detection_metrics.py'))}
 if args.stage!='preflight':recipe['train_feasibility_sha256']={name:sha(OUT/name)for name in ['train-feasibility.json','train-batch2-feasibility.json']}
 recipe_path=OUT/'execution-recipe.json'
 if recipe_path.exists()and args.stage!='lock':recipe['runtime_detector_sha256']=json.loads(recipe_path.read_text())['runtime_detector_sha256']
 if args.stage=='lock':
  if recipe_path.exists()and json.loads(recipe_path.read_text())!=recipe:raise RuntimeError('Recipe already locked differently')
  write(OUT/'runtime-detector-source-identity.json',{'path':'ml/agrivision_ml/detection.py','sha256':recipe['runtime_detector_sha256'],'purpose':'Record runtime implementation audited before training; later export-guard edits do not change trained model identity.'});(OUT/'runtime-detector-at-lock.py').write_bytes((ROOT/'ml/agrivision_ml/detection.py').read_bytes())
  write(recipe_path,recipe);print('LOCKED',sha(recipe_path));return
 if args.stage!='preflight'and(not recipe_path.exists()or json.loads(recipe_path.read_text())!=recipe):raise RuntimeError('Recipe or input drifted after locking')
 random.seed(RECIPE['seed']);np.random.seed(RECIPE['seed']);torch.manual_seed(RECIPE['seed']);torch.cuda.manual_seed_all(RECIPE['seed']);torch.set_num_threads(4)
 device=torch.device('cuda'if torch.cuda.is_available()else'cpu')
 if device.type!='cuda':raise RuntimeError('This training experiment requires its reserved GPU')
 m=model().to(device);train=[r for r in rows if r['split']=='train'];val=[r for r in rows if r['split']=='val']
 if args.stage=='preflight':
  if recipe_path.exists():raise RuntimeError('Feasibility must precede recipe lock')
  m.train();optimizer=torch.optim.SGD(m.parameters(),lr=.0025,momentum=.9,weight_decay=.0005);scaler=torch.amp.GradScaler('cuda');times=[];loss_values=[]
  for index in range(6):
   image,target=Frames(train)[index];torch.cuda.synchronize();began=time.monotonic();optimizer.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16):loss=sum(m([image.to(device)],[{key:value.to(device)for key,value in target.items()}]).values())
   if not torch.isfinite(loss):raise RuntimeError('Nonfinite preflight loss')
   scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(m.parameters(),10.);scaler.step(optimizer);scaler.update();torch.cuda.synchronize();times.append(time.monotonic()-began);loss_values.append(float(loss.detach()))
  report={'train_images_only':[r['id']for r in train[:6]],'seconds_per_image':times,'median_after_two_warmup':float(np.median(times[2:])),'finite_losses':loss_values,'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'parameters':sum(p.numel()for p in m.parameters()),'manifest_sha256':sha(manifest),'pretrained_sha256':sha(PRETRAINED),'normalization':'frozen_batch_norm','purpose':'Discarded TRAIN-only memory/speed feasibility; no checkpoint, validation or final predictions'}
  write(OUT/'train-feasibility.json',report);print(json.dumps(report),flush=True);return
 if args.stage=='train':
  if(OUT/'training-complete.json').exists():raise RuntimeError('Completed experiment is immutable')
  loader=DataLoader(Frames(train,True),batch_size=2,shuffle=True,num_workers=0,collate_fn=collate)
  optimizer=torch.optim.SGD([p for p in m.parameters()if p.requires_grad],lr=.0025,momentum=.9,weight_decay=.0005);scheduler=torch.optim.lr_scheduler.MultiStepLR(optimizer,milestones=[10,16],gamma=.1);scaler=torch.amp.GradScaler('cuda');best=-1.;stale=0;history=[];started=time.time()
  for epoch in range(1,21):
   m.train();loss_total=0.;epoch_start=time.time()
   for step,(images,targets)in enumerate(loader):
    if epoch==1:
     for group in optimizer.param_groups:group['lr']=.0025*(.1+.9*(step+1)/len(loader))
    images=[x.to(device)for x in images];targets=[{key:value.to(device)for key,value in t.items()}for t in targets];optimizer.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.float16):losses=m(images,targets);loss=sum(losses.values())
    if not torch.isfinite(loss):raise RuntimeError('Nonfinite detector loss')
    scaler.scale(loss).backward();scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(m.parameters(),10.);scaler.step(optimizer);scaler.update()
    loss_total+=float(loss.detach())
   scheduler.step();pred=predict(m,val,device);metrics=coco_metrics(PREPARED/'coco-val.json',pred);record={'epoch':epoch,'mean_loss':loss_total/len(loader),'seconds':time.time()-epoch_start,**metrics};history.append(record);print(json.dumps(record),flush=True);write(OUT/'history.json',history)
   if metrics['AP50']>best:
    best=metrics['AP50'];stale=0;torch.save(m.state_dict(),OUT/'weights.pt');write(OUT/'best-validation-predictions.json',pred);write(OUT/'selection.json',{'best_epoch':epoch,'selection_metric':'validation AP50','best_value':best,'recipe_sha256':sha(recipe_path),'manifest_sha256':sha(manifest),'weights_sha256':sha(OUT/'weights.pt'),'val_metrics':metrics})
   else:stale+=1
   if stale>=5:break
  selection=json.loads((OUT/'selection.json').read_text());val_pred=json.loads((OUT/'best-validation-predictions.json').read_text());threshold=select_threshold(val,val_pred);write(OUT/'validation-operating-point.json',threshold)
  metadata={'task':'disease_detection','architecture':RECIPE['architecture'],'labels':RECIPE['labels'],'label_names':{'carrot_alternaria_leaf_blight':'胡萝卜链格孢叶枯病'},'crop':'carrot','crop_id':'carrot','version':'carrot-optima-resnet50-v2-date-v1','input_size':960,'threshold':threshold['threshold'],'detector':{'min_size':960,'max_size':1280,'nms_iou_threshold':.5,'max_detections':50,'box_format':'normalized_xyxy','normalization':'frozen_batch_norm'},'development_only':True,'validated':False,'field_verified':False,'source_version':'optima-8339572-date-held-out-v1','weights_sha256':sha(OUT/'weights.pt'),'manifest_sha256':sha(manifest),'training_manifest_sha256':sha(manifest),'recipe_sha256':sha(recipe_path),'normalization':RECIPE['normalization'],'pretrained':{'url':recipe['pretrained_url'],'sha256':recipe['pretrained_sha256']},'selection':selection,'threshold_selection_eligible':threshold['eligible'],'limitations':json.loads((PREPARED/'report.json').read_text())['limitations']+['No thresholded detections means insufficient visual evidence, never a healthy diagnosis.','Detector scores are not calibrated probabilities of pathology.','Background false positives on asymptomatic carrot foliage require separate stress testing.']}
  write(OUT/'metadata.json',metadata);write(OUT/'training-complete.json',{'seconds':time.time()-started,'epochs_run':len(history),'weights_sha256':sha(OUT/'weights.pt'),'metadata_sha256':sha(OUT/'metadata.json'),'selection_sha256':sha(OUT/'selection.json'),'operating_point_sha256':sha(OUT/'validation-operating-point.json'),'recipe_sha256':sha(recipe_path),'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated()});return
 if not(OUT/'training-complete.json').exists():raise RuntimeError('Cannot test before validation is locked')
 complete=json.loads((OUT/'training-complete.json').read_text())
 if complete['weights_sha256']!=sha(OUT/'weights.pt')or complete['metadata_sha256']!=sha(OUT/'metadata.json'):raise RuntimeError('Weights or metadata changed before final forward')
 for key,name in [('operating_point_sha256','validation-operating-point.json'),('selection_sha256','selection.json'),('recipe_sha256','execution-recipe.json')]:
  if complete[key]!=sha(OUT/name):raise RuntimeError('Validation lock changed before final forward: '+name)
 if(OUT/'evaluation-test.json').exists()or(OUT/'test-predictions.json').exists():raise RuntimeError('Final predictions already exist; use cached report, do not rerun')
 m.load_state_dict(torch.load(OUT/'weights.pt',map_location=device,weights_only=True));test=[r for r in rows if r['split']=='test'];pred=predict(m,test,device);write(OUT/'test-predictions.json',pred);metrics=coco_metrics(PREPARED/'coco-test.json',pred);threshold=json.loads((OUT/'validation-operating-point.json').read_text());op=operating_point(test,pred,threshold['threshold']);passed=threshold['eligible']and metrics['AP50']>=.5 and metrics['AP50_95']>=.25 and op['precision']>=.8 and op['recall']>=.5
 write(OUT/'evaluation-test.json',{'task':'disease_detection','split':'test','labels':RECIPE['labels'],'date':'2021-09-02','metrics':metrics,'operating_point':op,'gate':RECIPE['test_gate'],'gate_passed':passed,'recipe_sha256':sha(recipe_path),'manifest_sha256':sha(manifest),'weights_sha256':sha(OUT/'weights.pt'),'metadata_sha256':sha(OUT/'metadata.json'),'predictions_sha256':sha(OUT/'test-predictions.json'),'limitations':json.loads((PREPARED/'report.json').read_text())['limitations']});print(json.dumps({'test_metrics':metrics,'operating_point':op,'gate_passed':passed}),flush=True)
if __name__=='__main__':main()

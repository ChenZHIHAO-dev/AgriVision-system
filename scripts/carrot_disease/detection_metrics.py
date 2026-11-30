"""COCO bounding-box AP and greedy IoU=.5 operating-point statistics."""
import contextlib,io
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

def iou(box,others):
 box=np.asarray(box,dtype=float);others=np.asarray(others,dtype=float)
 if not len(others):return np.empty(0)
 wh=np.maximum(0,np.minimum(box[2:],others[:,2:])-np.maximum(box[:2],others[:,:2]));inter=wh.prod(1)
 return inter/np.maximum(1e-12,np.prod(box[2:]-box[:2])+np.prod(others[:,2:]-others[:,:2],axis=1)-inter)

def operating_point(rows,predictions,threshold):
 true=0;false=0;gt_count=sum(len(r['boxes_xyxy'])for r in rows);images_with_detection=0
 for row,pred in zip(rows,predictions,strict=True):
  assert row['id']==pred['image_id'];matched=set();detected=False
  for index in sorted(range(len(pred['scores'])),key=lambda i:-pred['scores'][i]):
   if pred['scores'][index]<threshold:continue
   detected=True;overlap=iou(pred['boxes'][index],row['boxes_xyxy']);available=[i for i in range(len(overlap))if i not in matched and overlap[i]>=.5]
   if available:matched.add(max(available,key=lambda i:overlap[i]));true+=1
   else:false+=1
  images_with_detection+=detected
 return {'threshold':float(threshold),'iou_threshold':.5,'tp':true,'fp':false,'fn':gt_count-true,'precision':true/(true+false)if true+false else 0.,'recall':true/gt_count if gt_count else 0.,'images':len(rows),'annotated_boxes':gt_count,'images_with_detection':images_with_detection}

def select_threshold(rows,predictions):
 points=[operating_point(rows,predictions,round(t/100,2))for t in range(5,100)]
 eligible=[p for p in points if p['precision']>=.8 and p['tp']>=20]
 if not eligible:return {'eligible':False,'threshold':.99,'reason':'No validation score threshold achieves precision >= .80 with at least 20 true-positive boxes.','grid':points}
 best=max(eligible,key=lambda p:(p['recall'],p['precision'],p['threshold']))
 return {'eligible':True,**best,'rule':'Among validation thresholds .05:.01:.99 with precision >= .80 and TP >=20, maximize recall, then precision, then threshold.','grid':points}

def coco_metrics(coco_path,predictions):
 with contextlib.redirect_stdout(io.StringIO()):
  gt=COCO(str(coco_path));results=[]
  for p in predictions:
   for b,s in zip(p['boxes'],p['scores'],strict=True):results.append({'image_id':p['image_id'],'category_id':1,'bbox':[b[0],b[1],b[2]-b[0],b[3]-b[1]],'score':s})
  if results:dt=gt.loadRes(results)
  else:
   dt=COCO();dt.dataset={'images':gt.dataset['images'],'categories':gt.dataset['categories'],'annotations':[]};dt.createIndex()
  evaluation=COCOeval(gt,dt,'bbox');evaluation.params.imgIds=sorted(p['image_id']for p in predictions);evaluation.evaluate();evaluation.accumulate();evaluation.summarize()
 return {'AP50_95':float(evaluation.stats[0]),'AP50':float(evaluation.stats[1]),'AP75':float(evaluation.stats[2]),'AR100':float(evaluation.stats[8]),'coco_max_dets':[1,10,100],'model_output_cap':50,'images':len(predictions),'foreground_classes':1}

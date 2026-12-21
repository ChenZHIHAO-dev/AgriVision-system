"""Meaningful fixtures for localization, duplicate predictions and gate selection."""
import json,tempfile,unittest
from pathlib import Path
from detection_metrics import coco_metrics,operating_point,select_threshold
class MetricsTest(unittest.TestCase):
 def rows(self):return[{'id':i+1,'boxes_xyxy':[[10.,10.,30.,30.]]}for i in range(20)]
 def predictions(self):return[{'image_id':i+1,'boxes':[[10.,10.,30.,30.]],'scores':[.9],'labels':[1]}for i in range(20)]
 def test_exact_localization_and_threshold(self):
  rows=self.rows();pred=self.predictions();op=operating_point(rows,pred,.9);self.assertEqual((op['tp'],op['fp'],op['fn']),(20,0,0));self.assertEqual(op['precision'],1.);self.assertEqual(select_threshold(rows,pred)['threshold'],.9)
 def test_duplicate_is_false_positive(self):
  rows=self.rows();pred=self.predictions()
  for p in pred:p['boxes'].append([10.,10.,30.,30.]);p['scores'].append(.8)
  op=operating_point(rows,pred,.8);self.assertEqual((op['tp'],op['fp'],op['fn']),(20,20,0));self.assertEqual(op['precision'],.5)
 def test_background_detection_is_not_true_positive(self):
  rows=self.rows();pred=self.predictions()
  for p in pred:p['boxes']=[[40.,40.,60.,60.]]
  op=operating_point(rows,pred,.1);self.assertEqual((op['tp'],op['fp'],op['fn']),(0,20,20));self.assertFalse(select_threshold(rows,pred)['eligible'])
 def test_coco_exact_and_empty(self):
  rows=self.rows();pred=self.predictions()
  gt={'info':{},'images':[{'id':r['id'],'width':100,'height':100}for r in rows],'annotations':[{'id':r['id'],'image_id':r['id'],'category_id':1,'bbox':[10,10,20,20],'area':400,'iscrowd':0}for r in rows],'categories':[{'id':1,'name':'carrot_alternaria_leaf_blight'}]}
  with tempfile.TemporaryDirectory()as d:
   path=Path(d)/'gt.json';path.write_text(json.dumps(gt));metrics=coco_metrics(path,pred);self.assertAlmostEqual(metrics['AP50_95'],1.)
   for p in pred:p['boxes']=[];p['scores']=[];p['labels']=[]
   self.assertEqual(coco_metrics(path,pred)['AP50'],0.)
if __name__=='__main__':unittest.main()

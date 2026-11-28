import torch
import pytest
from scripts.crop_leaf_recognition.train import sampling_weights,retention_kd,val_summary

def test_sampler_preserves_all16_classes_and_separates_leaf_pool():
 rows=[{'label':str(i),'pool':'replay','source':'old','group':str(i)}for i in range(16)]
 rows +=[{'label':'15','pool':'new_leaf','source':'leaf','group':'x'}for _ in range(50)]
 w=sampling_weights(rows);w/=w.sum()
 assert float(w[-50:].sum())==pytest.approx(1/32)
 assert float(w[15])==pytest.approx(1/32)
 assert float(w[14])==pytest.approx(1/16)

def test_distillation_retains_newest_two_columns_and_ignores_new_leaf():
 logits=torch.zeros((2,16),requires_grad=True);teacher=torch.zeros((2,16));teacher[:,15]=8
 loss=retention_kd(logits,teacher,torch.tensor([True,False]));loss.backward()
 assert logits.grad[0,15]<0 and logits.grad[1].abs().sum()==0
 with pytest.raises(ValueError,match='Full16'):retention_kd(logits[:,:14],teacher,torch.tensor([True,False]))

def test_leaf_val_gain_cannot_hide_replay_regression():
 import numpy as np
 rows=[{'pool':'replay'},{'pool':'new_leaf'}];truth=np.array([0,1]);base=val_summary(truth,np.eye(16)[[0,2]],rows)
 bad=val_summary(truth,np.eye(16)[[2,1]],rows,base)
 assert not bad['retention_eligible']


def test_report_does_not_count_foliage_towards_single_leaf_minimum():
 from scripts.crop_leaf_recognition.report import leaf_scopes
 def block(n):
  matrix=[[0]*16 for _ in range(16)];matrix[0][0]=n
  return {'per_class':{'radish':{'images':n,'groups':1,'recall':1.,'accepted':n,'accepted_correct':n}},'accuracy':1.,'present_class_macro_f1':1.,'recognized':{'accepted':n,'accuracy':1.,'coverage':1.},'confusion_matrix':matrix}
 config=[{'name':'source','role':'independent_leaf','primary_domains':['pure_leaf','foliage_only']}]
 # Use label order to match the synthetic matrix; actual model order comes from metadata.
 result=leaf_scopes(config,{'_labels':['radish']+[str(i)for i in range(15)],'source':{'domains':{'pure_leaf':block(5),'foliage_only':block(25)}}})
 assert not result[0]['numeric_pass'] and result[1]['numeric_pass']
 assert result[0]['adequate_labels']==[]

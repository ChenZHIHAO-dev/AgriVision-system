import numpy as np
import pytest
from scripts.train_radish_pilot import only_development,choose_candidate,calibrate_logits,accepted

def test_search_rejects_test_rows():
 with pytest.raises(ValueError,match='Test data'):only_development([{'split':'test'}])
 assert only_development([{'split':'train'},{'split':'val'}])

def test_only_converged_val_score_selects_candidate_and_ties_stable():
 rows=[{'converged':True,'validation':{'macro_f1':.7},'id':'first'},{'converged':True,'validation':{'macro_f1':.7},'id':'second'},{'converged':False,'validation':{'macro_f1':1.},'id':'bad'}]
 assert choose_candidate(rows)['id']=='first'

def test_calibration_fallback_does_not_claim_accepted_success():
 report=calibrate_logits(np.zeros((40,4)),np.zeros(40,dtype=int))
 assert report['threshold']==.98 and report['margin']==.25 and report['accepted_supported']==0
 assert not accepted(np.full((40,4),.25),report).any()


def test_frozen_source_or_review_changes_abort_before_fit():
 from scripts.train_radish_pilot import verify_input_identity
 expected={key+'_sha256':'fixed'for key in ['manifest','labels','sources','review']}
 actual={key:'fixed'for key in ['manifest','labels','sources','review']}
 verify_input_identity(expected,actual)
 actual['review']='changed'
 with pytest.raises(ValueError,match='Frozen review'):verify_input_identity(expected,actual)


def test_unsupported_physical_group_cannot_enter_supported_data():
 from scripts.train_radish_pilot import validate_cohorts
 rows=[{'label':label,'split':split,'path':label+split,'sha256':label+split,'group':label+split}for label in ['a','b']for split in ['train','val','test']]
 outside=[{'label':'radish_mosaic','split':'test','path':'outside','sha256':'outside','group':'outside'}]
 validate_cohorts(rows,outside,['a','b'])
 outside[0]['group']='atrain'
 with pytest.raises(ValueError,match='group overlap'):validate_cohorts(rows,outside,['a','b'])

"""Stdlib metadata/logit fixtures only. No real model, image, GPU or fitting."""
import importlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0,str(Path(__file__).parents[2]))
from scripts.crop20_metrics import report,summarize
from scripts.crop20_launch import RESOURCE_CONDITIONS,validate_resource_receipt


def fixture():
    labels=['c'+str(i) for i in range(20)]
    rr=[{'label':l,'role':'old_val'} for l in labels[:16]]
    rr += [{'label':l,'role':'rtx_descriptive','id':'V'+str(i)} for i,l in enumerate(labels[16:])]
    rr += [{'label':labels[16],'role':'rtx_stress','id':'flag'}]
    logits={}
    for model,n in [('B0',16),('H16',16),('H20',20)]:
        logits[model]=[[20. if j==labels.index(r['label']) else 0. for j in range(n)] for r in rr]
    return logits,rr,labels


def test_metrics_fixed_roles_no_stress_accuracy():
    logits,rows,labels=fixture();r=report(logits,rows,labels,[{'ids':['V0','V1']}])
    assert r['models']['H20']['old_val']['accuracy']==1
    assert r['models']['H20']['rtx_descriptive']['accuracy']==1
    assert r['models']['H20']['retention']['passed_stop_rules']
    assert r['models']['H20']['rtx17_stress']['primary_accuracy'] is None
    assert r['models']['H20']['rtx_descriptive']['images']==4
    assert r['models']['H20']['candidate_scene_sensitivity']['weighted_denominator']==3
    assert r['models']['B0']['rtx_descriptive']['nll'] is None
    assert not r['H20_descriptive_warning_only']['release_eligible']
    json.dumps(r,allow_nan=False)


def test_new_column_steal_and_paired_errors():
    logits,rows,labels=fixture();logits['H20'][0]=[0.]*20;logits['H20'][0][16]=20
    r=report(logits,rows,labels,[])
    assert r['models']['H20']['new_column_steals']==1
    assert not r['models']['H20']['retention']['passed_stop_rules']
    assert r['models']['H20']['retention']['paired_accepted_error_table_B0_candidate']['(False, True)']==1
    assert r['models']['H20']['old16_conditional_argmax']['accuracy']==1


def test_stable_nll_and_explicit_no_acceptance():
    r=summarize([[1000.,-1000.],[0.,0.]],[1,0],['a','b'])
    assert r['nll']>999 and r['accepted_errors']==1 and r['coverage']==.5


def test_resource_exact_numbers_required():
    with pytest.raises(PermissionError):validate_resource_receipt({'decision':'resource_approved','conditions':{}})
    validate_resource_receipt({'decision':'resource_approved','conditions':RESOURCE_CONDITIONS})
    assert RESOURCE_CONDITIONS['resident_exception']=={'pid':37364,'name':'HipsDaemon'}


def test_resident_reuses_helper_without_process_probe():
    from scripts.maize_field_development import validate_resident
    r=validate_resident([37364],{'pid':37364,'name':'HipsDaemon'},query=lambda _:dict(pid=37364,name='HipsDaemon',creation_time_status='protected_unavailable'))
    assert r['listed']
    with pytest.raises(RuntimeError):validate_resident([999],{'pid':37364,'name':'HipsDaemon'},query=lambda _:None)


def test_parent_deadline_owned_cleanup_mock(tmp_path,monkeypatch):
    launch=importlib.import_module('scripts.crop20_launch')
    runtime=importlib.import_module('scripts.crop20_runtime')
    (tmp_path/'docs/local/r07-2026-12-06').mkdir(parents=True)
    config={'run_name':'fixture'};resource={'decision':'resource_approved','conditions':RESOURCE_CONDITIONS}
    monkeypatch.setattr(launch,'ROOT',tmp_path)
    monkeypatch.setattr(launch,'load',lambda p:resource if str(p)=='resource' else config)
    monkeypatch.setattr(runtime,'require_execution_receipts',lambda *a:None)
    calls=[]
    class Process:
        pid=123
        def wait(self,timeout):
            assert 0<timeout<=10800;return 0
    monkeypatch.setattr(launch,'start_owned',lambda cmd:(calls.append(cmd) or Process()))
    monkeypatch.setattr(launch,'cleanup_owned_tree',lambda process:calls.append('cleanup'))
    monkeypatch.setattr(sys,'argv',['fixture','--prepared','prepared','--execution','exec','--resource','resource'])
    launch.main()
    assert calls[-1]=='cleanup' and '--parent-deadline' in calls[0]
    receipt=json.loads((tmp_path/'docs/local/r07-2026-12-06/fixture-parent.json').read_text())
    assert receipt['status']=='completed_no_release'

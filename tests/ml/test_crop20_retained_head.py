"""Synthetic fixtures; small CPU tensors only, no model/cache loads or fitting."""
import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0,str(Path(__file__).parents[2]))
from scripts.crop20_retained_head import chunks,example_mean,optimizer_isolation,r20_metrics
from scripts.crop20_retained_head import digest_record,assert_digest,state_digest,memory_gate,wall_ledger,numeric_package_gate,mapped_load


def test_tail_uses_example_mean():
    sizes=chunks(6051)
    assert len(sizes)==48 and sizes[-1]==35 and sum(sizes)==6051
    assert sum(len(chunks(6051)) for _ in range(20))==960
    assert example_mean([(1.,128),(3.,35)])==(128+105)/163


def test_optimizer_identity_blocks_old_decay():
    old=SimpleNamespace(parameters=lambda:oldparams)
    oldparams=[SimpleNamespace(requires_grad=False),SimpleNamespace(requires_grad=False)]
    newparams=[SimpleNamespace(requires_grad=True),SimpleNamespace(requires_grad=True)]
    new=SimpleNamespace(parameters=lambda:newparams)
    optimizer=SimpleNamespace(param_groups=[{'params':newparams}])
    optimizer_isolation(old,new,optimizer)
    with pytest.raises(ValueError):optimizer_isolation(old,new,SimpleNamespace(param_groups=[{'params':oldparams+newparams}]))
    oldparams[0].requires_grad=True
    with pytest.raises(ValueError):optimizer_isolation(old,new,optimizer)


def test_concat_export_and_conditional_fixture():
    x=[2.,-1.];oldw=[[1.,2.],[3.,4.]];oldb=[.5,-.5];neww=[[5.,6.]];newb=[1.]
    linear=lambda w,b:[sum(a*v for a,v in zip(row,x))+bias for row,bias in zip(w,b)]
    fixed=linear(oldw,oldb);before=json.dumps([oldw,oldb])
    # Fake new-only update/decay illustrates separate storage; no optimizer fit.
    neww=[[.999*a-.01 for a in row] for row in neww]
    joined=linear(oldw+neww,oldb+newb)
    assert joined==fixed+linear(neww,newb) and joined[:2]==fixed
    assert json.dumps([oldw,oldb])==before


def test_report_r20_alias_leaves_history_untouched():
    labels=['c'+str(i) for i in range(20)]
    rr=[{'label':l,'role':'old_val'} for l in labels[:16]]+[{'label':l,'role':'rtx_descriptive','id':l} for l in labels[16:]]+[{'label':labels[-1],'role':'rtx_stress','id':'flag'}]
    b0=[[20. if j==labels.index(r['label']) else 0. for j in range(16)] for r in rr]
    r20=[[20. if j==labels.index(r['label']) else 0. for j in range(20)] for r in rr]
    gates={'old_macro_f1_max_drop':.01,'old_class_recall_max_drop':.05,'new_macro_f1_min':.8,'new_class_recall_min':.7}
    before=json.dumps(b0);out=r20_metrics(b0,r20,rr,labels,[],gates)
    assert set(out['models'])=={'B0','R20'} and json.dumps(b0)==before
    assert out['models']['R20']['rtx17_stress']['primary_accuracy'] is None
    assert out['frozen_pilot_gates']['old_joint_retention'] and out['frozen_pilot_gates']['new_descriptive_only']
    r20[0]=[0.]*20;r20[0][16]=20.
    out=r20_metrics(b0,r20,rr,labels,[],gates)
    assert not out['frozen_pilot_gates']['old_joint_retention']
    assert out['models']['R20']['old16_conditional_argmax']['accuracy']==1.


def test_source_laziness_seed_order_and_decay_isolation():
    source=(Path(__file__).parents[2]/'scripts/crop20_retained_head.py').read_text(encoding='utf8')
    tree=ast.parse(source)
    top_imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
    assert not any('torch' in ast.unparse(n) or 'PIL' in ast.unparse(n) for n in top_imports)
    assert source.index('torch.manual_seed(42);template=nn.Linear(768,20)')<source.index('new=nn.Linear(768,4)')<source.index('optimizer=torch.optim.AdamW(new.parameters()')
    assert 'optimizer.step()' in source and "old_state.items()" in source
    assert '.cuda(' not in source and 'Image.open' not in source


def test_sequential_digest_detects_mutation_missing_reorder_shape_dtype():
    first=digest_record('parameter:w',[2],'float32',b'abcdefgh')
    buffer=digest_record('buffer:nonpersistent',[1],'int64',b'12345678')
    expected=[first,buffer];assert_digest(expected,list(expected))
    changed=digest_record('parameter:w',[2],'float32',b'abcdEfgh')
    for actual in ([changed,buffer],[first],[buffer,first],[{**first,'shape':[1,2]},buffer],[{**first,'dtype':'int32'},buffer]):
        with pytest.raises(RuntimeError):assert_digest(expected,actual)


def test_memory_threshold_and_lifetime_accounting():
    for minimum in (1073741824,268435456,1395864372,536870912):
        memory_gate({'available_ram_bytes':minimum},minimum)
        with pytest.raises(RuntimeError):memory_gate({'available_ram_bytes':minimum-1},minimum)
    ledger=wall_ledger(2,598)
    assert ledger['total_charged_seconds']==ledger['lifetime_limit_seconds']==600


def test_digest_coverage_and_allocation_release_contract():
    source=(Path(__file__).parents[2]/'scripts/crop20_retained_head.py').read_text(encoding='utf8')
    tree=ast.parse(source)
    digest=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='state_digest'))
    assert 'for key,tensor in state.items()' in digest
    assert 'del view,array,byte_tensor,temporary' in digest
    assert 'backbone={k:v.clone()' not in source
    tree=ast.parse(source);fit=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='execute'))
    assert 'build_model' not in fit and 'restore_encoder(' not in fit
    assert fit.index("output/'development-metrics.json'")<fit.index('if not numeric_package_gate(metrics)')<fit.index('package_candidate(config,proposal,head')
    package=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='package_candidate'))
    assert package.count("strict=build_model(")==1
    assert package.index('del saved;gc.collect()')<package.index("checkpoint('pre_strict_construct'")
    assert "config['run_name']+('-worker.json'" in source


def test_serialized_encoder_digest_handles_noncontiguous_tensors_and_excludes_head():
    import torch
    state={'features.weight':torch.arange(12,dtype=torch.float32).reshape(3,4).t(),
           'features.counter':torch.tensor([3],dtype=torch.int64),
           'head.weight':torch.zeros(2,3)}
    original=state['features.weight'].clone()
    expected=state_digest(state)
    assert [row['key'] for row in expected]==['features.weight','features.counter']
    assert expected[0]['shape']==[4,3]
    assert torch.equal(state['features.weight'],original)
    state['head.weight'].add_(1)
    assert_digest(expected,state_digest(state))
    state['features.weight'][0,0]+=1
    with pytest.raises(RuntimeError):assert_digest(expected,state_digest(state))


def test_package_only_original_numeric_gates_unknown_stays_unmeasured():
    for old,new,expected in [(False,True,False),(True,False,False),(True,True,True)]:
        assert numeric_package_gate({'frozen_pilot_gates':{'old_joint_retention':old,'new_descriptive_only':new,'unknown_unmeasured':True}})==expected


def test_unsupported_mmap_fails_without_eager_fallback():
    calls=[]
    def reject(path,**kwargs):
        calls.append(kwargs);raise TypeError('mmap unsupported')
    with pytest.raises(TypeError):mapped_load(SimpleNamespace(load=reject),'opaque-checkpoint')
    assert len(calls)==1 and calls[0]['mmap'] is True and calls[0]['map_location']=='cpu'

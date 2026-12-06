import json
import ast
import copy
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from scripts.carrot_disease import yolo_worker as w


def test_offline_guard_blocks_network_children_and_optional_augmentation():
    code = """
from scripts.carrot_disease import yolo_worker as w
import socket, subprocess, sys
w.offline_guard()
assert sys.modules['albumentations'] is None
for call in (lambda: socket.getaddrinfo('example.com',443), lambda: subprocess.Popen([sys.executable,'-c','pass'])):
    try: call()
    except PermissionError: pass
    else: raise AssertionError('offline boundary bypassed')
"""
    subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)


def test_memory_watch_enforces_whole_gpu_and_reserved_margin():
    fake = SimpleNamespace(cuda=SimpleNamespace(mem_get_info=lambda:(1024*1024**2,6144*1024**2),
        max_memory_allocated=lambda:100, max_memory_reserved=lambda:100))
    watch = w.MemoryWatch(fake)
    assert watch.check()["free_now"] == 1024*1024**2
    fake.cuda.mem_get_info = lambda:(500*1024**2,6144*1024**2)
    with pytest.raises(RuntimeError, match="VRAM"):
        watch.check()
    fake.cuda.mem_get_info = lambda:(1024*1024**2,6144*1024**2)
    fake.cuda.max_memory_reserved = lambda:6000*1024**2
    with pytest.raises(RuntimeError, match="VRAM"):
        watch.check()
    fake.cuda.max_memory_reserved = lambda:100  # allocator peak reset must not erase failure
    with pytest.raises(RuntimeError, match="VRAM"):
        watch.check()


def approved_recipe():
    return json.loads(w.y.RECIPE.read_text(encoding='utf-8'))


def test_continuation_budget_binds_actual_prior_ledger(tmp_path):
    recipe=approved_recipe()
    assert w.validate_budget(recipe)==3450
    for key,value in [('wall_seconds',3451),('prior_supervisor_wall_seconds',13.0),('cumulative_original_seconds',7200)]:
        changed=copy.deepcopy(recipe);changed['budget'][key]=value
        with pytest.raises(ValueError):w.validate_budget(changed)
    forged=tmp_path/'forged.json';forged.write_text('{"wall_seconds":0}')
    with pytest.raises((OSError,ValueError)):w.validate_budget(recipe,tmp_path)


def test_cold_cost_not_multiplied_into_steady_projection():
    value=w.resource_projection([10.,.1,.2],[5.,.05,.1],2.)
    assert value==pytest.approx(12*(146*.2+197*.1)*1.3+2*(2+10+5)+30)
    with pytest.raises(ValueError):w.resource_projection([1.,2.],[1.,2.,3.],1.)
    with pytest.raises(ValueError):w.resource_projection([1.,float('nan'),2.],[1.,2.,3.],1.)


def test_both_prior_runs_cannot_be_omitted_or_relabelled():
    recipe=approved_recipe()
    for change in ('omit','sha','duration'):
        altered=copy.deepcopy(recipe)
        if change=='omit':altered['budget']['prior_runs'].pop()
        elif change=='sha':altered['budget']['prior_runs'][1]['sha256']='0'*64
        else:altered['budget']['prior_runs'][1]['wall_seconds']=0.
        with pytest.raises(ValueError):w.validate_budget(altered)


def test_mechanical_resource_policy_rechecks_margin_finite_and_remaining():
    recipe=approved_recipe();mem={'free_now':1024**3,'total':6*1024**3,'peak_reserved':3*1024**3}
    assert w.check_resource_conditions(recipe,917.,20.,mem)['remaining_seconds']==3430.
    for projection,elapsed in [(float('nan'),20.),(-1.,20.),(917.,2600.)]:
        with pytest.raises(RuntimeError):w.check_resource_conditions(recipe,projection,elapsed,mem)
    with pytest.raises(RuntimeError):w.check_resource_conditions(recipe,917.,20.,dict(mem,free_now=10))
    with pytest.raises(RuntimeError):w.check_resource_conditions(recipe,917.,20.,dict(mem,peak_reserved=6*1024**3))


def test_worker_contains_no_poststart_llm_wait_or_authorization_file_poll():
    tree=ast.parse(Path(w.__file__).read_text())
    worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    assert not any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='sleep' for n in ast.walk(worker))
    assert 'resource_closure' not in ast.unparse(worker)
    assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='check_resource_conditions' for n in ast.walk(worker))


def test_fp32_assertion_checks_all_state_sources_without_gpu():
    class Tensor:
        def __init__(self,dtype='fp32',floating=True):self.dtype=dtype;self.floating=floating;self.grad=None
        def is_floating_point(self):return self.floating
    torch=SimpleNamespace(Tensor=Tensor,float32='fp32')
    param,buffer,grad,ema_param,ema_buffer,moment=[Tensor() for _ in range(6)]
    param.grad=grad
    model=SimpleNamespace(parameters=lambda:[param],buffers=lambda:[buffer])
    ema=SimpleNamespace(ema=SimpleNamespace(parameters=lambda:[ema_param],buffers=lambda:[ema_buffer]))
    optimizer=SimpleNamespace(state={0:{'exp_avg':moment,'step':Tensor('int',False)}})
    w.assert_fp32(torch,model,ema,optimizer,gradients=True)
    for value in [param,buffer,grad,ema_param,ema_buffer,moment]:
        value.dtype='bf16'
        with pytest.raises(RuntimeError):w.assert_fp32(torch,model,ema,optimizer,gradients=True)
        value.dtype='fp32'


def test_bf16_gate_source_has_fixed_protocol_and_disabled_full_validation():
    # Static guard complements real synthetic Dataset fixture; no CUDA model required.
    tree=ast.parse(Path(w.__file__).read_text())
    worker=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='worker')
    contexts=[n for n in ast.walk(worker) if isinstance(n,ast.With)]
    enabled=[];disabled=[]
    for node in contexts:
        for item in node.items:
            call=item.context_expr
            if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='autocast':
                if any(k.arg=='enabled' and isinstance(k.value,ast.Constant) and k.value.value is False for k in call.keywords):disabled.append(node)
                else:enabled.append(node)
    assert len(enabled)==2 and len(disabled)==2
    val_gate=next(n for n in disabled if any(isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='postprocess' for c in ast.walk(n)))
    assert any(isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr=='loss' for c in ast.walk(val_gate))
    for node in enabled:
        assert not any(isinstance(c,ast.Call) and isinstance(c.func,ast.Attribute) and c.func.attr in ('backward','step','update') for c in ast.walk(node))
    assert approved_recipe()['review']['offline_import'].endswith('yolo-resume1-offline-import-receipt.json')
    with pytest.raises(ValueError):w.configure_recipe(w.PACKET/'yolo-bf16-approved-recipe.json')


def test_closure_absence_fails_before_runtime_import(monkeypatch, tmp_path):
    monkeypatch.setattr(w, "CLOSURE", tmp_path/"missing.json")
    monkeypatch.setattr(w,"validate_budget",lambda recipe:3585)
    with pytest.raises(FileNotFoundError):
        w.check_closure({})


def test_supervisor_kills_only_owned_worker_on_wall_timeout(monkeypatch, tmp_path):
    recipe = {"run_dir":"out"}
    monkeypatch.setattr(w, "ROOT", tmp_path)
    monkeypatch.setattr(w, "check_closure", lambda c:{})
    monkeypatch.setattr(w,"validate_budget",lambda recipe:3585)
    monkeypatch.setattr(w, "source_trace", lambda:{})
    monkeypatch.setattr(w.y, "load_json", lambda p:recipe)
    monkeypatch.setattr(w.y, "metadata_preflight", lambda c:{})
    actions=[]
    class FakeProcess:
        pid=765
        def __init__(self,*a,**kw): actions.append("start")
        def wait(self, timeout=None):
            if timeout is not None: raise subprocess.TimeoutExpired("fixture", timeout)
            return -1
        def kill(self): actions.append("kill_owned")
    monkeypatch.setattr(w.subprocess, "Popen", FakeProcess)
    assert w.supervise() == -1
    assert actions == ["start","kill_owned"]
    receipt=json.loads((tmp_path/"out/timeout.json").read_text())
    assert receipt["status"] == "resource_incomplete"
    assert receipt["terminated_pid"] == 765


@pytest.mark.skipif(not (w.ROOT/'.cache/yolo-runtime/ultralytics').is_dir(), reason="Optional isolated runtime not installed")
def test_pinned_runtime_dataset_and_native_validator_with_synthetic_pixels():
    code = """
from scripts.carrot_disease import yolo_worker as w
from scripts.carrot_disease import yolo_development as y
import tempfile
from pathlib import Path
from collections import defaultdict
recipe=y.load_json(y.RECIPE)
np,cv2,torch,tv,ultralytics=w.load_runtime(recipe)
from ultralytics.cfg import get_cfg
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer,DetectionValidator
with tempfile.TemporaryDirectory(dir=w.ROOT/'.cache') as directory:
    root=Path(directory)
    rows=[]
    for i,split in enumerate(('train','val')):
        p=root/(split+'.png')
        cv2.imwrite(str(p),np.zeros((960,1280,3),dtype=np.uint8))
        rows.append({'id':i,'path':str(p),'split':split,'width':1280,'height':960,'boxes_xyxy':[[100.,200.,300.,400.]]})
    cls=y.make_manifest_dataset(YOLODataset,rows,root,np)
    data={'names':{0:recipe['label']},'channels':3,'nc':1,'path':root}
    args=get_cfg(overrides=recipe['train'])
    for split in ('train','val'):
        filelist=root/(split+'.txt');filelist.write_text(str(root/(split+'.png'))+'\\n')
        ds=cls(str(filelist),manifest_split=split,imgsz=960 if split=='train' else 1280,batch_size=1,
            augment=split=='train',hyp=args,rect=split=='val',cache=False,stride=32,pad=0.,data=data,task='detect')
        batch=YOLODataset.collate_fn([ds[0]])
        assert tuple(batch['img'].shape)==((1,3,960,960) if split=='train' else (1,3,960,1280))
        if split=='val':
            assert batch['ratio_pad'][0]==((1.,1.),(0,0)),batch['ratio_pad']
            fixture_recipe=dict(recipe,data_root=str(root))
            _,validator_cls=y.make_runtime_classes(cls,DetectionTrainer,DetectionValidator,rows,fixture_recipe,root,lambda p,pr:None)
            validator=validator_cls(args={'conf':.001,'iou':.5,'max_det':100,'plots':False})
            validator.original_predictions=[]
            validator.device=torch.device('cpu')
            # Upstream metrics are isolated: this fixture targets native geometry/identity bridge.
            original=DetectionValidator.update_metrics
            DetectionValidator.update_metrics=lambda self,p,b:None
            pred={'bboxes':torch.tensor([[100.,200.,300.,400.]]),'conf':torch.tensor([.5]),'cls':torch.tensor([0.])}
            validator.update_metrics([pred],batch)
            assert validator.original_predictions[0]['boxes']==[[100.,200.,300.,400.]]
            assert validator.original_predictions[0]['image_id']==1
            DetectionValidator.update_metrics=original
"""
    result = subprocess.run([sys.executable,"-c",code],capture_output=True,text=True)
    assert result.returncode == 0, result.stdout + result.stderr

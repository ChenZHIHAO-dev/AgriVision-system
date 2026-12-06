"""Fixed crop20 parent/worker; metadata closure and CPU fixtures do not launch it."""
import time
PARENT_STARTED=time.perf_counter()
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from scripts.crop20_development import ROOT,load
from scripts.maize_field_development import start_owned,cleanup_owned_tree


RESOURCE_CONDITIONS={
    'parent_hard_wall_seconds':10800,'gpu_stage_seconds_max':7200,
    'cpu_total_seconds_max':3600,'io_decode_seconds_max':1800,
    'head_and_io_seconds_max':3300,'cleanup_reserve_seconds':30,
    'fp32_shape':[8,3,224,224],'warmup_forwards':2,'timed_forwards':3,
    'projection_multiplier':1.5,'feature_forecast_seconds_max':6600,
    'gpu_free_start_bytes_min':3*2**30,'gpu_total_bytes_min':int(5.5*2**30),
    'gpu_peak_allocated_bytes_max':5*2**30,'gpu_peak_reserved_bytes_max':int(5.5*2**30),
    'gpu_free_during_bytes_min':512*2**20,'disk_free_bytes_min':10*10**9,
    'resident_exception':{'pid':37364,'name':'HipsDaemon'},'cpu_threads':2,
    'raw_io_profile_per_source_family':8,'raw_io_profile_seconds_max':120}


class Evidence(dict):
    def __init__(self,path,started,**kwargs):
        super().__init__(**kwargs);self.path=Path(path);self.started=started
    def checkpoint(self):
        self['elapsed_parent_clock_seconds']=time.perf_counter()-self.started
        temp=self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(self,ensure_ascii=False,indent=2)+'\n',encoding='utf8');temp.replace(self.path)


def validate_resource_receipt(receipt):
    if receipt.get('conditions')!=RESOURCE_CONDITIONS or receipt.get('decision')!='resource_approved':
        raise PermissionError('Exact preapproved numeric resource conditions required')


def worker(args,deadline):
    from scripts.crop20_runtime import extract_once,fit_fixed_heads,require_execution_receipts
    evidence=Evidence(args.evidence,PARENT_STARTED,status='running',stage='cold_setup')
    evidence.checkpoint()
    try:
        require_execution_receipts(args.prepared,args.execution,args.resource)
        validate_resource_receipt(load(args.resource))
        path=extract_once(args.prepared,args.execution,args.resource,evidence,deadline)
        fit_fixed_heads(args.prepared,path,args.execution,args.resource,ROOT/load(ROOT/'configs/experiments/crop20-20261206.json')['output'],evidence,deadline)
        if evidence.get('io_decode_seconds',0)+evidence.get('head_seconds',0)>3600:
            raise RuntimeError('Combined CPU budget exceeded')
        evidence['status']='completed_no_release'
    except BaseException as error:
        evidence['status']='failed';evidence['error']=repr(error)
        raise
    finally:
        evidence.checkpoint()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--execution',type=Path,required=True)
    p.add_argument('--resource',type=Path,required=True)
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--parent-deadline',type=float,help=argparse.SUPPRESS)
    p.add_argument('--evidence',type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.worker:
        if sys.stdin.readline().strip()!='OWNED_JOB_READY' or args.parent_deadline is None:
            raise PermissionError('Owned-job handshake and parent absolute deadline required')
        worker(args,args.parent_deadline);return
    # Parent timer starts before parsing, validation, process spawn and all torch imports.
    from scripts.crop20_runtime import require_execution_receipts
    validate_resource_receipt(load(args.resource))
    require_execution_receipts(args.prepared,args.execution,args.resource)
    config=load(ROOT/'configs/experiments/crop20-20261206.json')
    receipt=ROOT/'docs/local/r07-2026-12-06'/(config['run_name']+'-parent.json')
    # Exclusive attempt claim prevents two parents passing the freshness check.
    with receipt.open('x',encoding='utf8') as stream:
        stream.write('{"status":"claimed_no_retry"}\n')
    deadline=PARENT_STARTED+10800
    evidence=Evidence(receipt,PARENT_STARTED,status='running',conditions=RESOURCE_CONDITIONS)
    evidence.checkpoint();process=None
    try:
        if time.perf_counter()>deadline-30:raise RuntimeError('Cold parent setup exhausted absolute allowance')
        command=[sys.executable,'-m','scripts.crop20_launch','--prepared',str(args.prepared.resolve()),'--execution',str(args.execution.resolve()),'--resource',str(args.resource.resolve()),'--worker','--parent-deadline',str(deadline),'--evidence',str(receipt.with_name(receipt.stem+'-worker.json'))]
        process=start_owned(command)
        code=process.wait(timeout=max(0,deadline-time.perf_counter()-30))
        evidence['worker_returncode']=code
        if code:raise RuntimeError('Owned worker failed')
        evidence['status']='completed_no_release'
    except BaseException as error:
        evidence['status']='failed';evidence['error']=repr(error);evidence.checkpoint();raise
    finally:
        try:
            if process is not None:cleanup_owned_tree(process)
        finally:
            evidence['owned_pid']=process.pid if process else None;evidence.checkpoint()


if __name__=='__main__':main()

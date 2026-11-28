"""The isolated candidate helper must never signal an unrelated process."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts import cloud_root_crop_candidate as cloud


def test_stop_refuses_an_unrelated_pid(tmp_path,monkeypatch):
 (tmp_path/'candidate.pid').write_text('123')
 cmdline=tmp_path/'cmdline';cmdline.write_bytes(b'production-api\x00uvicorn\x00')
 real_path=Path
 monkeypatch.setattr(cloud,'Path',lambda value:cmdline if str(value)=='/proc/123/cmdline'else real_path(value))
 calls=[];monkeypatch.setattr(cloud.os,'kill',lambda *args:calls.append(args))
 with pytest.raises(RuntimeError,match='PID identity differs'):cloud.stop(tmp_path)
 assert calls==[]
 assert(tmp_path/'candidate.pid').exists()


def test_stop_only_the_exact_candidate_and_removes_its_pid_file(tmp_path,monkeypatch):
 (tmp_path/'candidate.pid').write_text('123')
 cmdline=tmp_path/'cmdline';cmdline.write_bytes((str(Path(cloud.__file__).resolve())+'\x00serve\x00--base\x00'+str(tmp_path)).encode())
 real_path=Path
 monkeypatch.setattr(cloud,'Path',lambda value:cmdline if str(value)=='/proc/123/cmdline'else real_path(value))
 calls=[]
 def stop(pid,sig):calls.append((pid,sig));cmdline.write_bytes(b'')
 monkeypatch.setattr(cloud.os,'kill',stop)
 cloud.stop(tmp_path)
 assert calls==[(123,cloud.signal.SIGTERM)]
 assert not(tmp_path/'candidate.pid').exists()


def test_launch_detaches_one_process_and_refuses_a_second_launch(tmp_path,monkeypatch):
 calls=[]
 def popen(*args,**kwargs):calls.append((args,kwargs));return SimpleNamespace(pid=42)
 monkeypatch.setattr(cloud.subprocess,'Popen',popen)
 cloud.launch(tmp_path,Path('/opt/agrivision'),8096)
 assert(tmp_path/'candidate.pid').read_text()=='42'
 assert calls[0][0][0][2]=='serve'
 assert calls[0][1]['start_new_session']is True
 assert calls[0][1]['stdin']==cloud.subprocess.DEVNULL
 with pytest.raises(RuntimeError,match='PID file exists'):cloud.launch(tmp_path,Path('/opt/agrivision'),8096)
 assert len(calls)==1

"""Synthetic cache guards. Real forward/timing evidence is generated separately."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from io import BytesIO
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT), str(ROOT / "services/api")]
from app.config import Settings
from app.crop_recognition import CropRecognizer as Baseline
from app.schemas import CropRecognitionResponse

MODULE = Path(__file__).resolve().parents[2] / "services/api/app/crop_recognition_cache.py"
spec = importlib.util.spec_from_file_location("app.crop_cache_candidate", MODULE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.fixture
def system(tmp_path, monkeypatch):
    state = {"metadata": {"version": "fixture-v1", "release_stage": "owner_local_trial", "weights_sha256": "a"*64},
             "forwards": 0, "validations": 0, "reject": False}

    def metadata(self):
        state["validations"] += 1
        return deepcopy(state["metadata"])

    def predict(self, content):
        values = self.metadata()
        if values is None:
            return CropRecognitionResponse(status="model_unavailable")
        state["forwards"] += 1
        self._cache = (None, SimpleNamespace(metadata=values))
        return CropRecognitionResponse(status="uncertain" if state["reject"] else "recognized",
            crop_id=None if state["reject"] else "tomato", model_version=values["version"],
            organ="unknown", organ_source="model", organ_status="unvalidated",
            candidates=[{"id":"tomato","name":"Tomato","score":.9},{"id":"maize","name":"Maize","score":.1}])

    monkeypatch.setattr(Baseline, "metadata", metadata)
    monkeypatch.setattr(Baseline, "predict", predict)
    settings = Settings(root=ROOT,runtime=tmp_path/"runtime",models=tmp_path/"models",device="cpu",allow_owner_local_trial=True)
    return module.CropRecognizer(settings,cache_size=2), state


def test_same_photo_reuses_only_visual_observation_and_still_validates(system):
    recognizer,state=system
    first=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    second=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    assert state["forwards"]==1 and state["validations"]==2 and recognizer.cache_hits==1
    assert first.model_dump()==second.model_dump()
    assert second.organ_status=="unvalidated" and second.organ_source=="model"


def test_caller_mutation_and_other_photo_cannot_pollute_cached_response(system):
    recognizer,state=system
    first=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    first.candidates[0].name="caller-private-context"
    recognizer.predict(BytesIO(b"synthetic-photo-b"))
    again=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    assert again.candidates[0].name=="Tomato" and state["forwards"]==2
    assert "caller-private-context" not in str(again.model_dump())


@pytest.mark.parametrize("change", ["weights_sha256","version","ood"])
def test_changed_checkpoint_or_decision_metadata_cannot_reuse_result(system,change):
    recognizer,state=system
    recognizer.predict(BytesIO(b"synthetic-photo-a"))
    state["metadata"][change]={"threshold":.2} if change=="ood" else ("b"*64 if change=="weights_sha256" else "fixture-v2")
    result=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    assert state["forwards"]==2 and recognizer.cache_hits==0
    assert result.model_version==state["metadata"]["version"]


def test_failed_current_identity_validation_never_serves_stale_result(system):
    recognizer,state=system
    recognizer.predict(BytesIO(b"synthetic-photo-a"))
    state["metadata"]=None
    result=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    assert result.status=="model_unavailable" and recognizer.cache_hits==0


def test_rejection_is_not_promoted_to_recognition(system):
    recognizer,state=system
    state["reject"]=True
    first=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    again=recognizer.predict(BytesIO(b"synthetic-photo-a"))
    assert first.status==again.status=="uncertain" and again.crop_id is None
    assert state["forwards"]==1


def test_lru_is_bounded_and_concurrent_copies_stay_independent(system):
    recognizer,state=system
    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs=list(pool.map(lambda _:recognizer.predict(BytesIO(b"synthetic-photo-a")),range(2)))
    assert state["forwards"]==1
    outputs[0].candidates[0].name="case-one-only"
    assert outputs[1].candidates[0].name=="Tomato"
    for raw in (b"synthetic-photo-b",b"synthetic-photo-c",b"synthetic-photo-a"):
        recognizer.predict(BytesIO(raw))
    assert len(recognizer._observations)==2 and state["forwards"]==4


def test_path_and_memory_byte_identity_match(system,tmp_path):
    recognizer,state=system
    path=tmp_path/"synthetic.jpg"
    path.write_bytes(b"synthetic-photo-a")
    recognizer.predict(path)
    recognizer.predict(BytesIO(path.read_bytes()))
    assert state["forwards"]==1 and recognizer.cache_hits==1


def test_generation_identity_change_cannot_reuse_a_prior_generation(system):
    recognizer,state=system
    current=['generation-one']
    recognizer._generation_identity=lambda:current[0]
    recognizer.predict(BytesIO(b"same-photo"))
    recognizer.predict(BytesIO(b"same-photo"))
    assert state['forwards']==1
    current[0]='generation-two'
    recognizer.predict(BytesIO(b"same-photo"))
    assert state['forwards']==2

"""Host-independent fail-closed checks; real Linux seals have a separate smoke."""
import hashlib
from io import BytesIO

import pytest
from app.linux_sealed_artifact import SealedArtifact, UnsupportedImmutableLoad


def test_disabled_is_closed_before_any_input_read():
    class Forbidden:
        def read(self,*args):raise AssertionError('Disabled mode read an artifact')
    with pytest.raises(UnsupportedImmutableLoad,match='Disabled'):
        SealedArtifact(Forbidden(),'0'*64,max_bytes=32)


@pytest.mark.parametrize('digest',[None,'','0'*63,'G'*64,b'0'*64])
def test_invalid_full_content_pin_rejected(digest):
    with pytest.raises(ValueError,match='SHA256'):
        SealedArtifact(BytesIO(b''),digest,max_bytes=32)


@pytest.mark.parametrize('budget',[0,-1,True,None,2**31+1])
def test_unbounded_or_invalid_budget_rejected(budget):
    with pytest.raises(ValueError,match='bounded'):
        SealedArtifact(BytesIO(b''),hashlib.sha256(b'').hexdigest(),max_bytes=budget)


def test_explicit_enable_still_rejects_unsupported_platform(monkeypatch):
    import app.linux_sealed_artifact as module
    monkeypatch.setattr(module.sys,'platform','unsupported')
    with pytest.raises(UnsupportedImmutableLoad,match='unavailable'):
        SealedArtifact(BytesIO(b''),hashlib.sha256(b'').hexdigest(),max_bytes=32,enabled=True)

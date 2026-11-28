"""A failed Range response must never cause an unbounded source download."""
import io,zlib
import pytest
from scripts.pixelcrop_archive import RangeReader,rar_header,vint

class Response:
 def __init__(self,status,header,chunks):self.status_code=status;self.headers={'content-range':header};self.chunks=chunks;self.read=False
 def __enter__(self):return self
 def __exit__(self,*args):pass
 def iter_bytes(self,*args):self.read=True;yield from self.chunks
class Client:
 def __init__(self,response):self.response=response
 def stream(self,*args,**kwargs):return self.response

def test_full_archive_response_is_rejected_before_body_read():
 response=Response(200,None,[b'x'*100])
 with pytest.raises(ValueError,match='range not honored'):RangeReader('https://example.org/archive',100,Client(response)).read(8)
 assert not response.read

def test_oversize206_body_is_stopped_before_returning_data():
 response=Response(206,'bytes 0-7/100',[b'x'*9])
 with pytest.raises(ValueError,match='exceeds'):RangeReader('https://example.org/archive',100,Client(response)).read(8)

def test_exact_bounded_range_updates_position_and_byte_count():
 response=Response(206,'bytes 10-13/100',[b'ab',b'cd']);reader=RangeReader('https://example.org/archive',100,Client(response));reader.seek(10)
 assert reader.read(4)==b'abcd';assert reader.tell()==14;assert reader.bytes_downloaded==4

def test_rar_header_checksum_and_varint():
 assert vint(bytes([0xac,0x02]),0)==(300,2)
 # Simple non-solid main header: type1, flags0, archiveflags0.
 body=bytes([3,1,0,0]);header=(zlib.crc32(body)&0xffffffff).to_bytes(4,'little')+body
 assert rar_header(header)['kind']==1
 with pytest.raises(ValueError,match='checksum'):rar_header(bytes([header[0]^1])+header[1:])

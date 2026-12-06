"""Pure metadata and opaque-byte fixtures. Never import torch/Pillow or decode."""
import hashlib
import importlib.util
import pickle
import zipfile
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('crop20_fixture', Path(__file__).parents[2] / 'scripts/crop20_development.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def test_typed_relations_ignore_collection_and_model_sha():
    a = {'path':'a.jpg','source_url':'https://data.mendeley.com/datasets/x/1','model_sha256':'f'*64}
    b = {'path':'b.jpg',**{k:v for k,v in a.items() if k!='path'}}
    assert len(c.relation_components([a,b])[0]) == 2
    a['sha256'] = b['source_sha256'] = 'a'*64
    assert len(c.relation_components([a,b])[0]) == 1


def test_parent_transitive_final_closure():
    rr=[{'sha256':'a'}, {'parent_sha256':'a','sha256':'b'}, {'source_sha256':'b','role':'protected_final'}]
    assert c.relation_components(rr)[0] == [[0,1,2]]


def test_hierarchy_weights_and_cache_identity():
    rr=[{'label':'a','source':'x','group':'g'}]*2+[{'label':'b','source':'x','group':'g'}]
    assert c.sampling_weights(rr) == [.25,.25,.5]
    assert c.cache_key('a',{},rr) != c.cache_key('b',{},rr)
    assert c.cache_key('a',{},rr) != c.cache_key('a',{},list(reversed(rr)))


def test_zip_checks_without_pixels(tmp_path):
    data=b'opaque fixture not image'
    z=tmp_path/'fixture.zip'
    with zipfile.ZipFile(z,'w') as stream: stream.writestr('Original/a.jpg',data)
    row={'archive':'fixture.zip','member':'Original/a.jpg','bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    ds=c.ZipDataset([row],tmp_path)
    assert ds.read_bytes(row) == data
    assert len(ds.handles)==1
    assert ds.read_bytes(row) == data
    assert ds.__getstate__()['handles']=={}
    assert ds.__getstate__()['member_counts']=={}
    with pytest.raises(ValueError,match='size'): ds.read_bytes({**row,'bytes':1})
    with pytest.raises(ValueError,match='SHA'): ds.read_bytes({**row,'sha256':'0'*64})
    with pytest.raises(ValueError,match='Unsafe'): ds.read_bytes({**row,'member':'../a.jpg'})
    ds.close()
    assert not ds.handles


def test_crc_rejection(tmp_path):
    z=tmp_path/'bad.zip'
    with zipfile.ZipFile(z,'w',compression=zipfile.ZIP_STORED) as stream: stream.writestr('a.jpg',b'abcFIXTUREdef')
    z.write_bytes(z.read_bytes().replace(b'abcFIXTUREdef',b'abcBROKEN_def'))
    ds=c.ZipDataset([],tmp_path)
    with pytest.raises(zipfile.BadZipFile):
        ds.read_bytes({'archive':'bad.zip','member':'a.jpg','bytes':13,'sha256':'x'})
    ds.close()


def test_prepare_refuses_overwrite_before_reading_inputs(tmp_path):
    config=tmp_path/'config.json';config.write_text('{}')
    with pytest.raises(FileExistsError): c.prepare(config,tmp_path)


def test_duplicate_zip_member_rejected(tmp_path):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        with zipfile.ZipFile(tmp_path/'duplicates.zip','w') as z:
            z.writestr('a.jpg',b'a');z.writestr('a.jpg',b'a')
    ds=c.ZipDataset([],tmp_path)
    with pytest.raises(ValueError,match='ambiguous'):
        ds.read_bytes({'archive':'duplicates.zip','member':'a.jpg','bytes':1,'sha256':hashlib.sha256(b'a').hexdigest()})
    ds.close()


@pytest.mark.parametrize('name',['../x','/x','C:/x','a\\x'])
def test_path_escape(name):
    with pytest.raises(ValueError): c.safe_member(name)

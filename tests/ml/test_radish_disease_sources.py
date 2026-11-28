import hashlib
import pytest
from scripts.collect_radish_disease import primary_matches,LABELS

def test_mirror_pixels_without_primary_byte_identity_are_rejected():
 with pytest.raises(ValueError,match='primary author SHA'):primary_matches(b'not-the-published-jpeg',{})

def test_primary_join_retains_all_duplicate_source_identities():
 payload=b'author jpeg';digest=hashlib.sha256(payload).hexdigest();rows=[{'id':'a'},{'id':'b'}]
 actual,matches=primary_matches(payload,{digest:rows})
 assert actual==digest and matches==rows

def test_only_author_fresh_leaf_maps_to_healthy_reference():
 assert len(LABELS)==5
 assert [source for source,label in LABELS.items()if label=='healthy']==['Radish Fresh leaf']
 assert set(LABELS.values())=={'healthy','radish_black_leaf_spot','radish_downy_mildew','radish_mosaic','radish_flea_beetle'}

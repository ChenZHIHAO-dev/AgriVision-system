import pytest
from app.store import Store
from app.request_transaction import StagedDatabase,StaleTransaction

def record(key):
    return {'id':key,'created_at':'time','updated_at':'time','status':'identified'}

def test_actual_store_is_unmodified_until_journal_publishes(tmp_path):
    store=Store(tmp_path/'cases.sqlite3')
    transaction=StagedDatabase(store)
    try:
        with transaction.context():
            store.save('owner',record('one'))
            store.add_message('one',{'text':'staged'})
            assert store.get('owner','one')['id']=='one'
            assert store.messages('one')==[{'text':'staged'}]
        assert store.get('owner','one') is None
        transaction.publish()
        assert store.get('owner','one')['id']=='one'
        assert store.messages('one')==[{'text':'staged'}]
    finally:transaction.close()

def test_same_case_changed_read_cannot_overwrite_and_other_case_is_preserved(tmp_path):
    store=Store(tmp_path/'cases.sqlite3');store.save('owner',record('one'))
    transaction=StagedDatabase(store)
    try:
        with transaction.context():
            value=store.get('owner','one');value['status']='old-prediction';store.save('owner',value)
        changed=record('one');changed['status']='newer';store.save('owner',changed)
        store.save('other',record('other'))
        with pytest.raises(StaleTransaction):transaction.publish()
        assert store.get('owner','one')['status']=='newer'
        assert store.get('other','other')['id']=='other'
    finally:transaction.close()

def test_failed_sql_publish_never_installs_staged_photo(tmp_path):
    store=Store(tmp_path/'cases.sqlite3');transaction=StagedDatabase(store)
    path=tmp_path/'images/photo.jpg'
    try:
        with transaction.context():
            transaction.stage_image(path,b'synthetic')
            store.save('owner',record('one'))
        # A conflicting owner is detected by the actual replayed result read.
        store.save('other',record('one'))
        transaction.journal.append(('SELECT owner FROM cases WHERE id=?',('one',),[('owner',)],-1))
        with pytest.raises(StaleTransaction):transaction.publish()
        assert not path.exists()
        assert store.get('other','one')['id']=='one'
    finally:transaction.close()

import json
import numpy as np
import pytest
from kairon import HNSWIndex, IVFIndex, KDIndex, StaleCursorError, StaleFilterError
from kairon.calibration import index_fingerprint


@pytest.mark.parametrize('cls', [HNSWIndex, IVFIndex, KDIndex])
def test_upsert_replace_insert_and_persist(cls, tmp_path):
    index = cls.build([[0., 1.], [2., 3.], [4., 5.]], ids=[12, 8, 20])
    index.add_metadata([{'tag': 'old'}], [12])
    plan = index.compile_filter({'tag': 'old'})
    revision = index.revision
    index.upsert([[10., 11.], [6., 7.]], ids=[12, 3])
    assert index.ntotal == 4
    assert index.revision == revision + 1
    assert index.metadata_store.get(12) == {'tag': 'old'}
    assert index.search_exact([10., 11.], 1).results == [(12, 0.)]
    with pytest.raises(StaleFilterError):
        plan.check(index)
    path = tmp_path / 'index.json'; index.save(path)
    restored = cls.load(path)
    assert index_fingerprint(restored) == index_fingerprint(index)
    assert (restored.revision, restored.metadata_store.revision) == (index.revision, index.metadata_store.revision)
    assert restored.search_exact([10., 11.]).results == index.search_exact([10., 11.]).results
    index.upsert([[8., 9.]], [12], [{'tag': 'new'}])
    assert index.metadata_store.get(12) == {'tag': 'new'}


def test_failed_upsert_keeps_live_object(monkeypatch):
    index = HNSWIndex.build([[0.], [1.]], ids=[10, 20])
    original = index_fingerprint(index)
    for points, ids, metadata in [([[2.]], [10, 20], None), ([[float('nan')]], [10], None),
                                  ([[2.]], [10], [{'x': object()}])]:
        with pytest.raises((ValueError, TypeError)):
            index.upsert(points, ids, metadata)
        assert index_fingerprint(index) == original
    def fail(self):
        raise RuntimeError('injected rebuild failure')
    monkeypatch.setattr(HNSWIndex, '_rebuild_structure', fail)
    with pytest.raises(RuntimeError):
        index.upsert([[5.]], [10])
    assert index_fingerprint(index) == original


def test_changed_content_and_duplicate_keys_rejected(tmp_path):
    index = HNSWIndex.build([[0.], [1.]])
    path = tmp_path / 'index.json'; index.save(path)
    data = json.loads(path.read_text()); data['vectors'][0] = [9.]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='fingerprint'):
        HNSWIndex.load(path)
    path.write_text('{"version":1,"version":2}')
    with pytest.raises(ValueError, match='duplicate'):
        HNSWIndex.load(path)

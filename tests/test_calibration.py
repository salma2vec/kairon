import numpy as np
import pytest
from kairon import HNSWIndex
from kairon.calibration import calibrate, EmpiricalPolicy, index_fingerprint


def data():
    rng = np.random.default_rng(82)
    index = HNSWIndex.build(rng.normal(size=(70, 4)), M=6)
    cases = [{'id': str(i), 'query': q.tolist(), 'k': 4} for i, q in enumerate(rng.normal(size=(10, 4)))]
    return index, cases


def test_selection_roundtrip_and_disjoint_audit(tmp_path):
    index, cases = data()
    policy = calibrate(index, cases[:5], [5, 20, 70], target_recall=1.)
    assert policy.max_distances in {20, 70}
    restored = EmpiricalPolicy.from_dict(policy.to_dict())
    assert restored.to_dict() == policy.to_dict()
    audit = restored.audit(index, cases[5:])
    assert audit['queries'] == 5
    assert all(row['work'] <= policy.max_distances for row in audit['rows'])
    path = tmp_path / 'index.json'; index.save(path)
    loaded = HNSWIndex.load(path)
    assert index_fingerprint(loaded) == index_fingerprint(index)
    assert restored.search(loaded, cases[0]['query']).results


def test_no_tuning_on_audit_and_stale_policy():
    index, cases = data()
    policy = calibrate(index, cases[:5], [70])
    with pytest.raises(ValueError, match='disjoint'):
        policy.audit(index, cases[:1])
    with pytest.raises(ValueError, match='disjoint'):
        policy.audit(index, [{**cases[0], 'id': 'new-name'}])
    index.add_metadata([{'changed': True}], [0])
    with pytest.raises(ValueError, match='recalibrate'):
        policy.search(index, [0]*4)


def test_failed_calibration_and_duplicate_payloads():
    index, cases = data()
    with pytest.raises(ValueError, match='no tested budget'):
        calibrate(index, cases, [0], target_recall=1.)
    with pytest.raises(ValueError, match='duplicate query'):
        calibrate(index, [cases[0], {**cases[0], 'id': 'copy'}], [70])

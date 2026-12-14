import json
import numpy as np
import pytest

from kairon import HNSWIndex, DistanceMetric
from kairon.query import SearchBudget, WorkMeter


def test_exact_report_matches_independent_oracle_and_counts_work():
    rng = np.random.default_rng(76)
    values = rng.normal(size=(80, 4))
    ids = np.arange(80) * 11 - 200
    index = HNSWIndex.build(values, ids=ids)
    query = rng.normal(size=4)
    expected = sorted(zip(ids, np.sum((values-query)**2, axis=1)), key=lambda row:(row[1],row[0]))[:7]
    report = index.search_exact(query, 7)
    assert [i for i,_ in report.results] == [i for i,_ in expected]
    assert np.allclose([d for _,d in report.results], [d for _,d in expected])
    assert report.exact and report.stats['distance_evaluations'] == 80
    json.dumps(report.to_dict(), allow_nan=False)


def test_partial_scan_is_explicit_and_filters_count_only_eligible_vectors():
    index = HNSWIndex.build(np.arange(20, dtype=float).reshape(-1,1))
    index.add_metadata([{'group': i%4} for i in range(20)])
    report = index.search_exact([18], 3, filters={'group': 2}, budget=SearchBudget(2))
    assert report.status == 'budget_exhausted'
    assert report.stats['eligible'] == 5 and report.stats['distance_evaluations'] == 2
    assert {i for i,_ in report.results} == {2,6}
    full = index.search_exact([18],3,filters={'group':2},budget=SearchBudget(5))
    assert full.exact and [i for i,_ in full.results] == [18,14,10]


def test_zero_budget_and_empty_result_have_distinct_meanings():
    index = HNSWIndex.build(np.array([[0.], [1.]]))
    assert index.search_exact([0],1,budget=SearchBudget(0)).status == 'budget_exhausted'
    assert index.search_exact([0],0,budget=SearchBudget(0)).exact
    assert index.search_exact([0],1,filters={'absent':'x'},budget=SearchBudget(0)).exact


def test_distance_cache_does_not_spend_the_same_evaluation_twice():
    index = HNSWIndex.build(np.array([[0.], [1.]]))
    meter = WorkMeter(index,np.array([0.]),SearchBudget(1))
    assert meter.score(0) == meter.score(0) == 0
    assert meter.distances == 1 and meter.cache_hits == 1


@pytest.mark.parametrize('value', [-1, True, 2.5, float('inf')])
def test_budget_validation(value):
    with pytest.raises(ValueError): SearchBudget(value)


def test_cosine_zero_and_ties_keep_external_id_order():
    index = HNSWIndex.build(np.array([[0.,0.],[1.,0.],[2.,0.]]),ids=[30,10,-5],distance=DistanceMetric.COSINE)
    assert index.search_exact([1,0],3).results == [(-5,0.0),(10,0.0),(30,1.0)]

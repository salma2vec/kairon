import numpy as np
import pytest
from kairon import IVFIndex, DistanceMetric
from kairon.query import SearchBudget
from kairon.graph_search import StaleCursorError


@pytest.mark.parametrize('metric', [DistanceMetric.L2, DistanceMetric.COSINE])
def test_full_search_oracle_and_resume(metric):
    rng = np.random.default_rng(15)
    points = rng.normal(size=(180, 7))
    index = IVFIndex.build(points, ids=np.arange(180) * 9, nlist=9, distance=metric)
    index.add_metadata([{'tag': i % 4} for i in range(180)])
    for query in rng.normal(size=(8, 7)):
        cursor = index.begin_search(query, 6, filters={'tag': 2})
        for budget in [0, 4, 10, 20]:
            report = cursor.advance(SearchBudget(budget))
            fresh = index.search_budgeted(query, 6, filters={'tag': 2}, budget=SearchBudget(budget))
            assert report.to_dict() == fresh.to_dict()
            assert report.stats['distance_evaluations'] <= budget
        report = cursor.advance()
        assert report.exact
        assert report.results == index.search_exact(query, 6, filters={'tag': 2}).results


def test_ball_bound_saves_distant_list_and_preserves_ties():
    index = IVFIndex.build(np.array([[0.], [1.], [100.], [101.]]), ids=[8, 3, 9, 10], nlist=2)
    report = index.search_budgeted([0.], 1)
    assert report.results == [(8, 0.)]
    assert report.stats['bounded_pruning']
    assert report.stats['vector_evaluations'] == 2
    index.add([[0.]], ids=[1])
    assert index.search_budgeted([0.], 1).results == [(1, 0.)]
    index.delete([1])
    assert index.search_budgeted([0.], 1).results == [(8, 0.)]


def test_probe_limit_not_exact_without_proof():
    index = IVFIndex.build(np.array([[0.], [2.], [4.], [6.]]), nlist=2)
    report = index.search_budgeted([3.], 4, nprobe=1)
    assert report.status == 'approximate'
    assert len(report.results) == 2
    cursor = index.begin_search([1.])
    index.add([[7.]])
    with pytest.raises(StaleCursorError):
        cursor.advance()


def test_centroid_work_and_expansions_count():
    index = IVFIndex.build(np.array([[0.], [1.], [20.], [21.]]), nlist=2)
    report = index.search_budgeted([0.], 2, budget=SearchBudget(2, 0))
    assert report.stats['centroid_evaluations'] == 2
    assert report.stats['vector_evaluations'] == 0
    assert report.stats['expansions'] == 0
    assert report.status == 'budget_exhausted'

import numpy as np
import pytest
from kairon import HNSWIndex, IVFIndex, KDIndex, SearchBudget


@pytest.mark.parametrize('cls', [HNSWIndex, IVFIndex, KDIndex])
def test_sparse_exact_dispatch(cls):
    index = cls.build(np.arange(200, dtype=float).reshape(100, 2))
    index.add_metadata([{'label': i % 20} for i in range(100)])
    index.metadata_store.enable_indexing('label')
    report = index.search_report([0, 1], 3, filters={'label': 9}, budget=SearchBudget(10))
    assert report.exact
    assert report.stats['strategy'] == 'exact'
    assert report.stats['distance_evaluations'] == 5
    assert report.stats['indexed_lookups'] == 1
    assert report.results == index.search_exact([0, 1], 3, filters={'label': 9}).results


@pytest.mark.parametrize('cls,strategy', [(HNSWIndex, 'graph'), (IVFIndex, 'ivf')])
def test_broad_dispatch_honors_work(cls, strategy):
    index = cls.build(np.random.default_rng(2).normal(size=(100, 4)))
    report = index.search_report([0]*4, budget=SearchBudget(8), exact_threshold=10)
    assert report.stats['strategy'] == strategy
    assert report.stats['distance_evaluations'] <= 8
    assert not report.exact
    assert index.search_report([0]*4, budget=SearchBudget(100)).exact


def test_explicit_incompatible_and_invalid_threshold():
    index = KDIndex.build([[0.], [1.]])
    with pytest.raises(ValueError, match='incompatible'):
        index.search_report([0.], strategy='graph')
    with pytest.raises(ValueError, match='exact_threshold'):
        index.search_report([0.], exact_threshold=True)
    assert index.search_report([0.], filters={'missing': 'none'}).exact

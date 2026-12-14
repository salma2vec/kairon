import numpy as np
import pytest
from kairon import HNSWIndex
from kairon.query import SearchBudget


def graph():
    index = HNSWIndex.build(np.arange(6, dtype=float).reshape(-1, 1), M=2)
    index.layers = [{0: {1, 2}, 1: {0, 3}, 2: {0, 4}, 3: {1, 5}, 4: {2, 5}, 5: {3, 4}}]
    index.max_level = 0
    index.entry_point = 0
    index.add_metadata([{'keep': i == 5} for i in range(6)], [0, 1, 2, 3, 4, 5])
    return index


def test_two_hop_prioritizes_eligible_without_cutting_bridges():
    index = graph()
    filt = {'keep': True}
    plain = index.search_budgeted([5], 1, filters=filt, entry_points=[3], budget=SearchBudget(2))
    bridged = index.search_budgeted([5], 1, filters=filt, entry_points=[1],
                                     bridge_mode='two_hop', budget=SearchBudget(2))
    assert plain.results == []  # scores entry 3 and neighbor 1 first
    assert bridged.results == [(5, 0.0)]
    assert bridged.exact
    assert bridged.stats['distance_evaluations'] == 2
    assert bridged.stats['bridge_expansions'] == 2
    assert bridged.stats['observed_valid_ratio'] == .5


def test_bridge_expansion_budget_and_resume():
    index = graph()
    cursor = index.begin_search([5], 1, filters={'keep': True}, entry_points=[1], bridge_mode='two_hop')
    first = cursor.advance(SearchBudget(2, 1))
    assert first.status == 'budget_exhausted'
    assert first.stats['expansions'] == 1
    final = cursor.advance(SearchBudget(2, 3))
    fresh = index.search_budgeted([5], 1, filters={'keep': True}, entry_points=[1], bridge_mode='two_hop', budget=SearchBudget(2, 3))
    assert final.to_dict() == fresh.to_dict()
    assert final.exact


def test_probe_ratios_and_invalid_mode():
    index = graph()
    report = index.search_budgeted([5], 1, filters={'keep': True}, budget=SearchBudget(0))
    assert report.stats['observed_valid_ratio'] is None
    assert report.stats['prospective_valid_ratio'] is None
    with pytest.raises(ValueError, match='bridge_mode'):
        index.begin_search([0], bridge_mode='prune')

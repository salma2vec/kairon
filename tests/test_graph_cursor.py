import numpy as np
import pytest
from kairon import HNSWIndex
from kairon.query import SearchBudget
from kairon.graph_search import StaleCursorError


def line_graph():
    index=HNSWIndex.build(np.arange(5,dtype=float).reshape(-1,1),M=2)
    index.layers=[{i:({i-1} if i else set())|({i+1} if i<4 else set()) for i in range(5)}]
    index.max_level=0;index.node_levels={i:0 for i in range(5)};index.entry_point=0
    index.add_metadata([{'keep':i==4} for i in range(5)])
    return index


def test_filtered_out_vertices_remain_bridges_and_resume_does_not_rescore():
    index=line_graph();cursor=index.begin_search([4],1,filters={'keep':True})
    report=cursor.advance(SearchBudget(3))
    assert report.status=='budget_exhausted' and report.results==[]
    assert report.stats['distance_evaluations']==3
    report=cursor.advance(SearchBudget(5))
    assert report.exact and report.results==[(4,0.0)]
    assert report.stats['distance_evaluations']==5
    again=cursor.advance(SearchBudget(5))
    assert again.to_dict()==report.to_dict()


def test_resumed_and_uninterrupted_execution_match():
    rng=np.random.default_rng(18);index=HNSWIndex.build(rng.normal(size=(90,5)),M=5)
    query=rng.normal(size=5);cursor=index.begin_search(query,6)
    for budget in [0,1,5,15,35]: result=cursor.advance(SearchBudget(budget))
    fresh=index.search_budgeted(query,6,budget=SearchBudget(35))
    assert result.to_dict()==fresh.to_dict()
    final=cursor.advance(SearchBudget())
    assert final.results==index.search_exact(query,6).results
    assert final.exact and final.stats['distance_evaluations']==90


def test_expansion_limit_is_hard_and_can_be_extended():
    index=line_graph();cursor=index.begin_search([4],1)
    result=cursor.advance(SearchBudget(5,0))
    assert result.stats['expansions']==0 and result.stats['distance_evaluations']==1
    assert result.status=='budget_exhausted'
    assert cursor.advance(SearchBudget(5,5)).exact


def test_disconnected_graph_does_not_claim_exact_global_ranking():
    index=line_graph();index.layers[0][2].remove(3)
    result=index.search_budgeted([4],1,filters={'keep':True})
    assert result.status=='approximate' and result.results==[]
    assert result.stats['termination']=='graph frontier exhausted'


@pytest.mark.parametrize('change',['add','delete','metadata'])
def test_cursors_fail_closed_after_public_mutations(change):
    index=line_graph();cursor=index.begin_search([0],1)
    if change=='add': index.add([[9]],ids=[9])
    elif change=='delete': index.delete([2])
    else:index.metadata_store.add(0,{'keep':True})
    with pytest.raises(StaleCursorError):cursor.advance(SearchBudget(2))


def test_resumed_budget_cannot_relabel_work_as_smaller():
    cursor=line_graph().begin_search([4],1)
    cursor.advance(SearchBudget(3))
    with pytest.raises(ValueError,match='cumulative'):cursor.advance(SearchBudget(2))

import numpy as np
import pytest
from kairon import HNSWIndex
from kairon.metadata import StaleFilterError


def dataset():
    index = HNSWIndex.build(np.arange(6, dtype=float).reshape(-1,1))
    index.add_metadata([{'label':True}, {'label':1}, {'label':1.0}, {'label':False}, {'label':None}, {}])
    return index


@pytest.mark.parametrize('indexed', [False, True])
def test_boolean_and_number_predicates_have_identical_typed_scan_and_posting_semantics(indexed):
    index = dataset()
    if indexed: index.metadata_store.enable_indexing('label')
    assert index.compile_filter({'label':True}).ids == {0}
    assert index.compile_filter({'label':1}).ids == {1,2}
    assert index.compile_filter({'label':{'in':[False,None]}}).ids == {3,4}
    assert index.compile_filter({'not':{'label':True}}).ids == {1,2,3,4,5}


def test_compiled_plan_reports_index_usage_and_reuses_eligible_ids():
    index = dataset(); index.metadata_store.enable_indexing('label')
    plan = index.compile_filter({'and':[{'label':1},{'not':{'label':False}}]})
    assert plan.indexed_lookups == 2 and plan.metadata_rows_tested == 0
    assert [i for i,_ in index.search_exact([2],2,filters=plan).results] == [2,1]
    copy = plan.expression; copy.clear()
    assert plan.expression != {}


@pytest.mark.parametrize('change', ['add', 'delete', 'metadata', 'direct_metadata'])
def test_compiled_filters_fail_after_mutation(change):
    index=dataset(); plan=index.compile_filter({'label':1})
    if change=='add': index.add([[8]],ids=[8])
    elif change=='delete': index.delete([1])
    elif change=='metadata': index.add_metadata([{'label':'new'}],ids=[1])
    else: index.metadata_store.add(1,{'label':'new'})
    with pytest.raises(StaleFilterError): index.search_exact([0],1,filters=plan)


def test_filter_plan_cannot_be_reused_for_a_different_index():
    first,second=dataset(),dataset()
    with pytest.raises(StaleFilterError): first.compile_filter({}).check(second)


def test_excessive_filter_nesting_is_rejected():
    expression={'label':1}
    for _ in range(40): expression={'not':expression}
    with pytest.raises(ValueError,match='nested'): dataset().compile_filter(expression)

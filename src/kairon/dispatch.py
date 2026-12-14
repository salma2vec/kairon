"""An inspectable selectivity-aware dispatcher; no learned recall promise."""
from numbers import Integral
from .metadata import FilterPlan
from .query import SearchBudget


def search(index, query, k=10, *, filters=None, budget=None, strategy='auto', exact_threshold=64,
           bridge_mode='two_hop', nprobe=None):
    from .hnsw import HNSWIndex
    from .ivf import IVFIndex
    if strategy not in {'auto', 'exact', 'graph', 'ivf'}:
        raise ValueError('strategy must be auto, exact, graph or ivf')
    if isinstance(exact_threshold, bool) or not isinstance(exact_threshold, Integral) or exact_threshold < 0:
        raise ValueError('exact_threshold must be nonnegative')
    if budget is not None and not isinstance(budget, SearchBudget):
        raise ValueError('budget must be SearchBudget')
    plan = filters if isinstance(filters, FilterPlan) else index.compile_filter({} if filters is None else filters)
    eligible = len(plan.check(index))
    chosen = strategy
    reason = 'explicit strategy'
    if strategy == 'auto':
        fits = budget is not None and budget.max_distances is not None and eligible <= budget.max_distances
        if eligible <= exact_threshold or fits:
            chosen, reason = 'exact', 'eligible scan fits threshold or distance budget'
        elif isinstance(index, HNSWIndex):
            chosen, reason = 'graph', 'large eligible set on a graph index'
        elif isinstance(index, IVFIndex):
            chosen, reason = 'ivf', 'large eligible set on an IVF index'
        else:
            chosen, reason = 'exact', 'index has no bounded approximate cursor'
    if chosen == 'exact':
        result = index.search_exact(query, k, filters=plan, budget=budget)
    elif chosen == 'graph' and isinstance(index, HNSWIndex):
        result = index.search_budgeted(query, k, filters=plan, budget=budget, bridge_mode=bridge_mode)
    elif chosen == 'ivf' and isinstance(index, IVFIndex):
        result = index.search_budgeted(query, k, filters=plan, budget=budget, nprobe=nprobe)
    else:
        raise ValueError('requested strategy is incompatible with the index')
    result.stats.update(dispatch=reason, requested_strategy=strategy,
                        selectivity=eligible / index.ntotal if index.ntotal else 0.,
                        metadata_rows_tested=plan.metadata_rows_tested,
                        indexed_lookups=plan.indexed_lookups)
    return result

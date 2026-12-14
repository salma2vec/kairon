"""Observable search contracts: counted work is distinct from measured recall."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
import math

from .index_base import distance_values
from .metadata import FilterPlan


@dataclass(frozen=True)
class SearchBudget:
    """Hard limits on distance evaluations and graph/list expansions.

    Metadata evaluation and Python bookkeeping are reported separately. These
    limits are not wall-clock latency guarantees.
    """
    max_distances: int | None = None
    max_expansions: int | None = None

    def __post_init__(self):
        for name in ("max_distances", "max_expansions"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or None")


@dataclass
class SearchReport:
    results: list[tuple[int, float]]
    status: str
    stats: dict

    @property
    def exact(self):
        return self.status == "exact"

    def to_dict(self):
        return {"results": [[int(i), float(d)] for i, d in self.results],
                "status": self.status, "exact": self.exact, "stats": dict(self.stats)}


class BudgetExhausted(Exception):
    pass


class WorkMeter:
    def __init__(self, index, query, budget=None):
        if budget is not None and not isinstance(budget, SearchBudget):
            raise ValueError("budget must be SearchBudget or None")
        self.index, self.query = index, query
        self.budget = budget or SearchBudget()
        self.cache = {}
        self.distances = self.centroid_distances = self.expansions = self.cache_hits = 0

    def distance(self, vector):
        if self.budget.max_distances is not None and self.distances >= self.budget.max_distances:
            raise BudgetExhausted("distance budget")
        value = float(distance_values(self.query, vector[None, :], self.index.distance)[0])
        if not math.isfinite(value):
            raise ValueError("distance overflow: rescale vectors before searching")
        self.distances += 1
        return value

    def score(self, vector_id):
        if vector_id in self.cache:
            self.cache_hits += 1
            return self.cache[vector_id]
        value = self.distance(self.index.vectors[vector_id])
        self.cache[vector_id] = value
        return value

    def expand(self):
        if self.budget.max_expansions is not None and self.expansions >= self.budget.max_expansions:
            raise BudgetExhausted("expansion budget")
        self.expansions += 1

    def stats(self, eligible, strategy, reason):
        return {"strategy": strategy, "eligible": len(eligible), "index_size": self.index.ntotal,
                "distance_evaluations": self.distances,
                "vector_evaluations": len(self.cache), "centroid_evaluations": self.centroid_distances,
                "expansions": self.expansions, "cache_hits": self.cache_hits,
                "revision": self.index.revision, "termination": reason}


def eligible_ids(index, filters):
    if isinstance(filters, FilterPlan):
        return filters.check(index)
    values = set(index.vectors)
    return values if filters is None else index.metadata_store.filter_ids(filters, values)


def ranked(meter, eligible, k):
    return sorted(((i, value) for i, value in meter.cache.items() if i in eligible),
                  key=lambda row: (row[1], row[0]))[:k]


def search_exact(index, query, k=10, *, filters=None, budget=None):
    """Scan eligible vectors; a partial scan never claims an exact result."""
    query, k = index._query(query, k)
    eligible = eligible_ids(index, filters)
    meter = WorkMeter(index, query, budget)
    status, reason = "exact", "all eligible vectors scored"
    if k:
        try:
            for vector_id in sorted(eligible):
                meter.score(vector_id)
        except BudgetExhausted as error:
            status, reason = "budget_exhausted", str(error)
    else:
        reason = "empty result requested"
    return SearchReport(ranked(meter, eligible, k), status, meter.stats(eligible, "exact", reason))

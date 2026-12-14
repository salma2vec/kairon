"""Incremental IVF search with conservative Euclidean ball pruning."""
from __future__ import annotations

import math
from numbers import Integral
import numpy as np

from .index_base import DistanceMetric
from .query import SearchBudget, SearchReport, WorkMeter, BudgetExhausted, eligible_ids, ranked
from .graph_search import StaleCursorError


class IVFCursor:
    def __init__(self, index, query, k=10, *, filters=None, nprobe=None):
        from .ivf import IVFIndex
        if not isinstance(index, IVFIndex):
            raise ValueError('IVFCursor requires IVFIndex')
        if nprobe is not None and (isinstance(nprobe, bool) or not isinstance(nprobe, Integral) or nprobe < 1):
            raise ValueError('nprobe must be positive or None')
        self.index = index
        self.query, self.k = index._query(query, k)
        self.eligible = frozenset(eligible_ids(index, filters))
        self.revision = (index.revision, index.metadata_store.revision)
        self.meter = WorkMeter(index, self.query)
        self.nprobe = index.nlist if nprobe is None else min(int(nprobe), index.nlist)
        self.probed = 0
        self.pruned = False
        self.remaining_lower_bound = None
        self.finished = self.k == 0 or not self.eligible
        self.pending = None
        self.started = False
        self.generator = self._walk()

    def _bound(self, cluster, distance):
        if self.index.distance != DistanceMetric.L2:
            return 0.0
        radius = self.index.list_radii[cluster]
        if not math.isfinite(radius):
            return 0.0
        # Expand the data ball and lower the query-center norm. Rounding slack
        # deliberately disables aggressive pruning near equal-distance ties.
        norm = math.sqrt(distance)
        slack = 64 * np.finfo(float).eps * max(1., norm, radius)
        gap = max(0., math.nextafter(norm, -math.inf) - radius - slack)
        return max(0., math.nextafter(gap * gap, -math.inf))

    def _walk(self):
        order = []
        for cluster, center in enumerate(self.index.centroids):
            if not (self.eligible & set(self.index.inverted_lists[cluster])):
                continue
            distance = yield ('centroid', center)
            order.append((self._bound(cluster, distance), distance, cluster))
        order.sort()
        for lower, _, cluster in order:
            self.remaining_lower_bound = lower
            best = ranked(self.meter, self.eligible, self.k)
            if len(best) == self.k and lower > best[-1][1]:
                self.pruned = True
                return
            if self.probed >= self.nprobe:
                return
            yield ('expand', None)
            self.probed += 1
            for i in sorted(self.eligible & set(self.index.inverted_lists[cluster])):
                yield ('score', i)
        self.remaining_lower_bound = None

    def advance(self, budget=None):
        if self.revision != (self.index.revision, self.index.metadata_store.revision):
            raise StaleCursorError('index changed after cursor creation; start a new query')
        budget = budget or SearchBudget()
        if not isinstance(budget, SearchBudget):
            raise ValueError('budget must be SearchBudget')
        if ((budget.max_distances is not None and budget.max_distances < self.meter.distances)
                or (budget.max_expansions is not None and budget.max_expansions < self.meter.expansions)):
            raise ValueError('resumed budgets are cumulative and cannot be below work already used')
        self.meter.budget = budget
        reason = 'probe limit reached'
        if not self.finished:
            try:
                if not self.started:
                    self.pending = next(self.generator)
                    self.started = True
                while self.pending is not None:
                    kind, value = self.pending
                    if kind == 'centroid':
                        value = self.meter.distance(value)
                        self.meter.centroid_distances += 1
                    elif kind == 'score':
                        value = self.meter.score(value)
                    else:
                        value = self.meter.expand()
                    self.pending = self.generator.send(value)
            except StopIteration:
                self.finished = True
                self.pending = None
            except BudgetExhausted as error:
                reason = str(error)
        exact = self.k == 0 or self.eligible <= self.meter.cache.keys() or self.pruned
        if exact:
            status = 'exact'
            reason = 'remaining L2 balls excluded' if self.pruned else 'all eligible vectors scored'
        else:
            status = 'approximate' if self.finished else 'budget_exhausted'
        stats = self.meter.stats(self.eligible, 'ivf', reason)
        stats.update(probed_lists=self.probed, probe_limit=self.nprobe,
                     remaining_lower_bound=self.remaining_lower_bound,
                     bounded_pruning=self.pruned, resumable=not self.finished)
        return SearchReport(ranked(self.meter, self.eligible, self.k), status, stats)

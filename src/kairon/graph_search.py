"""Resumable best-first graph traversal with exact cumulative work limits."""
from __future__ import annotations

import heapq
from numbers import Integral

from .query import SearchBudget, SearchReport, WorkMeter, BudgetExhausted, eligible_ids, ranked


class StaleCursorError(ValueError):
    pass


class GraphCursor:
    """Explore HNSW layers without silently scanning the filtered corpus.

    Nonmatching vertices remain traversable. This is a budgeted traversal, not a
    recall guarantee. Increasing cumulative budgets resumes pending work without
    repeating distances. Mutations through the public API invalidate a cursor.
    """
    def __init__(self, index, query, k=10, *, filters=None, entry_points=None, bridge_mode="score"):
        from .hnsw import HNSWIndex
        if not isinstance(index, HNSWIndex):
            raise ValueError("GraphCursor requires HNSWIndex")
        if bridge_mode not in {"score", "two_hop"}:
            raise ValueError("bridge_mode must be score or two_hop")
        self.bridge_mode = bridge_mode
        self.bridge_expansions = 0
        self.index = index
        self.query, self.k = index._query(query, k)
        self.eligible = frozenset(eligible_ids(index, filters))
        self.revision = (index.revision, index.metadata_store.revision)
        self.meter = WorkMeter(index, self.query)
        if entry_points is not None:
            entry_points = list(entry_points)
            if any(isinstance(i, bool) or not isinstance(i, Integral) or i not in index.vectors for i in entry_points):
                raise ValueError("entry points must be existing integer IDs")
            if not entry_points and index.ntotal:
                raise ValueError("a nonempty graph needs at least one entry point")
            entry_points = sorted(set(int(i) for i in entry_points))
        self.entry_points = entry_points
        self.frontier = []
        self.seen = set()
        self.finished = self.k == 0 or not self.eligible
        self.pending = None
        self.generator = self._walk()
        self.started = False

    def _walk(self):
        if not self.index.vectors:
            return
        if self.entry_points is None:
            entry = self.index.entry_point
            best = yield ("score", entry)
            for layer in range(self.index.max_level, 0, -1):
                while True:
                    yield ("expand", entry)
                    current = entry
                    for neighbor in sorted(self.index.layers[layer].get(current, ())):
                        value = yield ("score", neighbor)
                        if (value, neighbor) < (best, entry):
                            entry, best = neighbor, value
                    if entry == current:
                        break
            entries = [entry]
        else:
            entries = self.entry_points
        for entry in entries:
            value = yield ("score", entry)
            self.seen.add(entry)
            heapq.heappush(self.frontier, (value, entry))
        while self.frontier:
            _, node = heapq.heappop(self.frontier)
            yield ("expand", node)
            neighbors = set(self.index.layers[0].get(node, ()))
            if self.bridge_mode == "two_hop":
                # Probe topology through nonmatching neighbors before spending
                # distances on them. They remain candidates, so connectivity
                # is never removed by the predicate.
                for bridge in sorted(neighbors - self.eligible - self.seen):
                    yield ("expand", bridge)
                    self.bridge_expansions += 1
                    neighbors.update(self.index.layers[0].get(bridge, ()))
                ordered = sorted(neighbors, key=lambda i: (i not in self.eligible, i))
            else:
                ordered = sorted(neighbors)
            for neighbor in ordered:
                if neighbor in self.seen:
                    continue
                value = yield ("score", neighbor)
                self.seen.add(neighbor)
                heapq.heappush(self.frontier, (value, neighbor))

    def _check_revision(self):
        if self.revision != (self.index.revision, self.index.metadata_store.revision):
            raise StaleCursorError("index changed after cursor creation; start a new query")

    def advance(self, budget=None):
        self._check_revision()
        budget = budget or SearchBudget()
        if not isinstance(budget, SearchBudget):
            raise ValueError("budget must be SearchBudget")
        if ((budget.max_distances is not None and budget.max_distances < self.meter.distances)
                or (budget.max_expansions is not None and budget.max_expansions < self.meter.expansions)):
            raise ValueError("resumed budgets are cumulative and cannot be below work already used")
        self.meter.budget = budget
        reason = "graph frontier exhausted"
        if not self.finished:
            try:
                if not self.started:
                    self.pending = next(self.generator)
                    self.started = True
                while self.pending is not None:
                    kind, node = self.pending
                    value = self.meter.score(node) if kind == "score" else self.meter.expand()
                    # Every eligible score is enough for an exact filtered ranking,
                    # even when other graph vertices remain unexplored.
                    if self.eligible <= self.meter.cache.keys():
                        self.finished = True
                        break
                    self.pending = self.generator.send(value)
            except StopIteration:
                self.finished = True
                self.pending = None
            except BudgetExhausted as error:
                reason = str(error)
        exact = self.k == 0 or self.eligible <= self.meter.cache.keys()
        if exact:
            status, reason = "exact", "all eligible vectors scored" if self.k else "empty result requested"
        else:
            status = "approximate" if self.finished else "budget_exhausted"
        stats = self.meter.stats(self.eligible, "graph", reason)
        stats.update({"frontier_size": len(self.frontier), "scored_eligible": len(self.eligible & self.meter.cache.keys()),
                      "resumable": not self.finished, "metadata_revision": self.revision[1],
                      "bridge_mode": self.bridge_mode, "bridge_expansions": self.bridge_expansions,
                      "observed_valid_ratio": (len(self.eligible & self.meter.cache.keys()) / len(self.meter.cache)
                                               if self.meter.cache else None),
                      "prospective_valid_ratio": (sum(i in self.eligible for _, i in self.frontier) / len(self.frontier)
                                                  if self.frontier else None)})
        return SearchReport(ranked(self.meter, self.eligible, self.k), status, stats)

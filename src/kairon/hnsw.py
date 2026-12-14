"""Seeded hierarchical navigable small-world graph, implemented in Python.

Upper layers use greedy routing; layer zero uses best-first ef-bounded search.
Construction uses beam search and a diversity neighbor heuristic.
"""
import heapq
import math
from numbers import Integral
import numpy as np
from .index_base import Index, DistanceMetric, matrix, distance_values


class HNSWIndex(Index):
    def __init__(self, d, M=16, ef_construct=200, distance=DistanceMetric.L2, seed=42):
        super().__init__(d, distance, seed)
        if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (M, ef_construct)):
            raise ValueError("M and ef_construct must be integers")
        if M < 2 or ef_construct < M:
            raise ValueError("require M >= 2 and ef_construct >= M")
        self.M, self.ef_construct = int(M), int(ef_construct)
        self.entry_point, self.max_level = None, -1
        self.node_levels, self.layers = {}, []

    @classmethod
    def build(cls, points, ids=None, **params):
        points = matrix(points)
        index = cls(points.shape[1], **params)
        index.add(points, ids)
        return index

    def _greedy(self, query, entry, layer):
        current = (self._compute_distance(query, self.vectors[entry]), entry)
        while True:
            neighbors = sorted(self.layers[layer].get(current[1], ()))
            if not neighbors:
                return current[1]
            ranked = self._rank(query, neighbors, 1)
            candidate = (ranked[0][1], ranked[0][0])
            if candidate >= current:
                return current[1]
            current = candidate

    def _search_layer(self, query, entries, ef, layer):
        visited = set(entries)
        initial = [(self._compute_distance(query, self.vectors[i]), i) for i in entries]
        candidates = initial.copy()
        heapq.heapify(candidates)
        best = [(-d, -i) for d, i in initial]
        heapq.heapify(best)
        while len(best) > ef:
            heapq.heappop(best)
        while candidates:
            distance, node = heapq.heappop(candidates)
            worst = (-best[0][0], -best[0][1])
            if len(best) >= ef and (distance, node) > worst:
                break
            unseen = sorted(self.layers[layer].get(node, set()) - visited)
            visited.update(unseen)
            if not unseen:
                continue
            distances = distance_values(query, np.stack([self.vectors[i] for i in unseen]), self.distance)
            for neighbor, dist in zip(unseen, distances):
                item = (float(dist), neighbor)
                if len(best) < ef or item < (-best[0][0], -best[0][1]):
                    heapq.heappush(candidates, item)
                    heapq.heappush(best, (-item[0], -neighbor))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted([(-d, -i) for d, i in best])

    def _select_neighbors(self, candidates, limit):
        chosen, deferred = [], []
        for distance, node in sorted(candidates):
            if len(chosen) >= limit:
                break
            if all(self._compute_distance(self.vectors[node], self.vectors[other]) > distance
                   for other in chosen):
                chosen.append(node)
            else:
                deferred.append(node)
        for node in deferred:
            if len(chosen) == limit:
                break
            chosen.append(node)
        return set(chosen)

    def _insert(self, vector_id):
        vector = self.vectors[vector_id]
        level = int(-math.log(max(float(self._rng.random()), np.finfo(float).tiny)) / math.log(self.M))
        self.node_levels[vector_id] = level
        while len(self.layers) <= level:
            self.layers.append({})
        for layer in range(level + 1):
            self.layers[layer][vector_id] = set()
        if self.entry_point is None:
            self.entry_point, self.max_level = vector_id, level
            return
        entry = self.entry_point
        for layer in range(self.max_level, level, -1):
            entry = self._greedy(vector, entry, layer)
        entries = [entry]
        for layer in range(min(level, self.max_level), -1, -1):
            candidates = self._search_layer(vector, entries, self.ef_construct, layer)
            limit = 2 * self.M if layer == 0 else self.M
            selected = self._select_neighbors(candidates, self.M)
            self.layers[layer][vector_id] = selected
            for neighbor in sorted(selected):
                links = self.layers[layer][neighbor]
                links.add(vector_id)
                if len(links) > limit:
                    ranked = [(self._compute_distance(self.vectors[neighbor], self.vectors[i]), i)
                              for i in sorted(links)]
                    self.layers[layer][neighbor] = self._select_neighbors(ranked, limit)
            entries = [node for _, node in candidates]
        if level > self.max_level:
            self.entry_point, self.max_level = vector_id, level

    def add(self, points, ids=None):
        points, ids = self._prepare_add(points, ids)
        for vector_id, vector in zip(ids, points):
            self._store(vector_id, vector)
            self._insert(vector_id)

    def search(self, query, k=10, *, ef_search=50, filters=None, hybrid_weight=None):
        query, k = self._query(query, k)
        if isinstance(ef_search, bool) or not isinstance(ef_search, Integral) or ef_search <= 0:
            raise ValueError("ef_search must be a positive integer")
        special = self._special_search(query, k, filters, hybrid_weight)
        if special is not None:
            return special
        if k == 0:
            return []
        entry = self.entry_point
        for layer in range(self.max_level, 0, -1):
            entry = self._greedy(query, entry, layer)
        candidates = self._search_layer(query, [entry], max(k, int(ef_search)), 0)
        return [(node, distance) for distance, node in candidates[:k]]

    def begin_search(self, query, k=10, *, filters=None, entry_points=None, bridge_mode="score"):
        from .graph_search import GraphCursor
        return GraphCursor(self, query, k, filters=filters, entry_points=entry_points, bridge_mode=bridge_mode)

    def search_budgeted(self, query, k=10, *, filters=None, budget=None, entry_points=None, bridge_mode="score"):
        return self.begin_search(query, k, filters=filters, entry_points=entry_points, bridge_mode=bridge_mode).advance(budget)

    def _rebuild_structure(self):
        self.entry_point, self.max_level = None, -1
        self.node_levels, self.layers = {}, []
        self._rng = np.random.default_rng(self.seed)
        for vector_id in self.vectors:
            self._insert(vector_id)

    def _parameters(self):
        return {**super()._parameters(), "M": self.M, "ef_construct": self.ef_construct}

    def _dump_structure(self):
        return {"entry_point": self.entry_point, "max_level": self.max_level,
                "node_levels": self.node_levels,
                "layers": [{str(i): sorted(links) for i, links in layer.items()} for layer in self.layers],
                "rng": self._rng.bit_generator.state}

    def _restore_structure(self, state):
        levels = {int(i): int(level) for i, level in state["node_levels"].items()}
        layers = [{int(i): set(links) for i, links in layer.items()} for layer in state["layers"]]
        expected_max = max(levels.values(), default=-1)
        if set(levels) != set(self.vectors) or any(level < 0 for level in levels.values()):
            raise ValueError("invalid HNSW node levels")
        if state["max_level"] != expected_max or len(layers) != expected_max + 1:
            raise ValueError("invalid HNSW layer count")
        entry = state["entry_point"]
        if (self.vectors and (entry not in levels or levels[entry] != expected_max)) or (not self.vectors and entry is not None):
            raise ValueError("invalid HNSW entry point")
        for level, graph in enumerate(layers):
            if set(graph) != {i for i, height in levels.items() if height >= level}:
                raise ValueError("invalid HNSW layer membership")
            limit = 2 * self.M if level == 0 else self.M
            for node, links in graph.items():
                if node in links or not links <= set(graph) or len(links) > limit:
                    raise ValueError("invalid HNSW links")
        self.node_levels, self.layers = levels, layers
        self.entry_point, self.max_level = entry, expected_max
        self._rng.bit_generator.state = state["rng"]

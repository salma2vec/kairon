"""Balanced KD-tree with exact bounding-box branch-and-bound search."""
from dataclasses import dataclass
from enum import Enum
import heapq
from numbers import Integral
import numpy as np
from .index_base import Index, DistanceMetric, matrix


class SplitStrategy(str, Enum):
    MEDIAN = "median"
    VARIANCE = "variance"


@dataclass
class _Node:
    lower: np.ndarray
    upper: np.ndarray
    ids: list
    left: object = None
    right: object = None


class KDIndex(Index):
    def __init__(self, d, leaf_size=10, split_strategy=SplitStrategy.MEDIAN,
                 distance=DistanceMetric.L2, seed=42):
        super().__init__(d, distance, seed)
        if isinstance(leaf_size, bool) or not isinstance(leaf_size, Integral) or leaf_size < 1:
            raise ValueError("leaf_size must be a positive integer")
        self.leaf_size = int(leaf_size)
        self.split_strategy = SplitStrategy(split_strategy)
        self.root, self._space, self._has_zero = None, {}, False

    @classmethod
    def build(cls, points, ids=None, **params):
        points = matrix(points)
        result = cls(points.shape[1], **params)
        result.add(points, ids)
        return result

    def _rebuild_structure(self):
        self._space, self._has_zero = {}, False
        for i, vector in self.vectors.items():
            norm = np.linalg.norm(vector)
            self._has_zero |= norm == 0
            self._space[i] = vector / norm if self.distance == DistanceMetric.COSINE and norm > 0 else vector

        def build(ids):
            values = np.stack([self._space[i] for i in ids])
            node = _Node(values.min(axis=0), values.max(axis=0), ids)
            if len(ids) <= self.leaf_size:
                return node
            spread = values.var(axis=0) if self.split_strategy == SplitStrategy.VARIANCE else np.ptp(values, axis=0)
            axis = int(np.argmax(spread))
            if spread[axis] == 0:
                return node
            order = sorted(ids, key=lambda i: (self._space[i][axis], i))
            middle = len(order) // 2
            node.ids = []
            node.left, node.right = build(order[:middle]), build(order[middle:])
            return node
        self.root = build(list(self.vectors)) if self.vectors else None

    def add(self, points, ids=None):
        points, ids = self._prepare_add(points, ids)
        for i, vector in zip(ids, points):
            self._store(i, vector)
        self._rebuild_structure()

    def search(self, query, k=10, *, filters=None, hybrid_weight=None, ef_search=None):
        query, k = self._query(query, k)
        special = self._special_search(query, k, filters, hybrid_weight)
        if special is not None:
            return special
        if k == 0:
            return []
        norm = np.linalg.norm(query)
        if self.distance == DistanceMetric.COSINE and (norm == 0 or self._has_zero):
            return self._rank(query, self.vectors, k)
        space_query = query / norm if self.distance == DistanceMetric.COSINE else query
        factor = 0.5 if self.distance == DistanceMetric.COSINE else 1.0
        best = []

        def bound(node):
            delta = np.maximum(np.maximum(node.lower - space_query, space_query - node.upper), 0)
            return float(delta @ delta) * factor

        def visit(node):
            if len(best) == k and bound(node) > -best[0][0] + 1e-12:
                return
            if node.ids:
                for i, distance in self._rank(query, node.ids, len(node.ids)):
                    item = (-distance, -i)
                    if len(best) < k:
                        heapq.heappush(best, item)
                    elif item > best[0]:
                        heapq.heapreplace(best, item)
            else:
                first, second = sorted((node.left, node.right), key=bound)
                visit(first)
                visit(second)
        visit(self.root)
        return sorted([(-i, -distance) for distance, i in best], key=lambda item: (item[1], item[0]))

    def _parameters(self):
        return {**super()._parameters(), "leaf_size": self.leaf_size,
                "split_strategy": self.split_strategy.value}

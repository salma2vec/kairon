"""Shared contracts for the small, in-process vector indexes."""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from numbers import Integral
import numpy as np
from .metadata import MetadataStore, hybrid_score


class DistanceMetric(str, Enum):
    L2 = "l2"
    COSINE = "cosine"


def distance_values(query, points, metric):
    """Squared L2, or 1-cosine; a zero vector has cosine distance one."""
    query = np.asarray(query, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    if metric == DistanceMetric.L2:
        delta = points - query
        return np.einsum("ij,ij->i", delta, delta)
    denominator = np.linalg.norm(points, axis=1) * np.linalg.norm(query)
    similarities = np.divide(points @ query, denominator,
                             out=np.zeros(len(points)), where=denominator > 0)
    return 1.0 - np.clip(similarities, -1.0, 1.0)


def matrix(points, d=None):
    values = np.asarray(points, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("vectors must have shape (n, positive dimension)")
    if d is not None and values.shape[1] != d:
        raise ValueError(f"expected dimension {d}, got {values.shape[1]}")
    if not np.isfinite(values).all():
        raise ValueError("vectors must be finite")
    return values.copy()


class Index(ABC):
    def __init__(self, d, distance=DistanceMetric.L2, seed=42):
        if isinstance(d, bool) or not isinstance(d, Integral) or d <= 0:
            raise ValueError("dimension must be a positive integer")
        self.d = int(d)
        self.distance = DistanceMetric(distance)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self.vectors = {}
        self.metadata_store = MetadataStore()
        self._next_id = 0
        self._revision = 0

    @property
    def revision(self):
        return self._revision

    @property
    def ntotal(self):
        return len(self.vectors)

    def _prepare_add(self, points, ids):
        points = matrix(points, self.d)
        ids = list(range(self._next_id, self._next_id + len(points))) if ids is None else list(ids)
        if len(ids) != len(points):
            raise ValueError("ids and vectors must have equal length")
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
            raise ValueError("IDs must be integers")
        ids = [int(i) for i in ids]
        if len(set(ids)) != len(ids) or any(i in self.vectors for i in ids):
            raise ValueError("IDs must be unique; delete before replacing a vector")
        return points, ids

    def _store(self, vector_id, vector):
        self.vectors[vector_id] = vector.copy()
        self._next_id = max(self._next_id, vector_id + 1)
        self._revision += 1

    def _query(self, query, k):
        query = np.asarray(query, dtype=np.float64)
        if query.shape != (self.d,) or not np.isfinite(query).all():
            raise ValueError(f"query must be a finite vector of shape ({self.d},)")
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 0:
            raise ValueError("k must be a nonnegative integer")
        return query, min(int(k), self.ntotal)

    def _compute_distance(self, first, second):
        return float(distance_values(first, np.asarray(second)[None, :], self.distance)[0])

    def _rank(self, query, ids, k, hybrid_weight=None):
        ids = sorted(set(ids))
        if not ids or k == 0:
            return []
        distances = distance_values(query, np.stack([self.vectors[i] for i in ids]), self.distance)
        values = [(i, float(d)) for i, d in zip(ids, distances)]
        if hybrid_weight is not None:
            values = [(i, hybrid_score(d, (self.metadata_store.get(i) or {}).get("score", 0.0),
                                       hybrid_weight)) for i, d in values]
        return sorted(values, key=lambda item: (item[1], item[0]))[:k]

    def _special_search(self, query, k, filters, hybrid_weight):
        # Exact fallback is explicit: sparse filters/global metadata costs must
        # not lose matches merely because ANN visited another region.
        if filters is not None or hybrid_weight is not None:
            ids = set(self.vectors)
            if filters is not None:
                ids = self.metadata_store.filter_ids(filters, ids)
            if hybrid_weight is not None:
                hybrid_score(0.0, 0.0, hybrid_weight)
            return self._rank(query, ids, k, hybrid_weight)
        return None

    def add_metadata(self, metadata, ids=None):
        ids = list(self.vectors) if ids is None else list(ids)
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
            raise ValueError("metadata IDs must be integers")
        ids = [int(i) for i in ids]
        metadata = list(metadata)
        if len(ids) != len(metadata) or any(i not in self.vectors for i in ids):
            raise ValueError("metadata needs one entry per existing requested ID")
        self.metadata_store.add_batch(ids, metadata)
        if ids:
            self._revision += 1

    def delete(self, ids):
        ids = [int(ids)] if isinstance(ids, Integral) and not isinstance(ids, bool) else list(ids)
        if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
            raise ValueError("IDs must be integers")
        removed = 0
        for i in ids:
            if i in self.vectors:
                del self.vectors[i]
                self.metadata_store.delete(i)
                removed += 1
        if removed:
            self._rebuild_structure()
            self._revision += 1
        return removed

    def upsert(self, points, ids, metadata=None):
        """Atomically replace/add a batch; omitted metadata preserves old values.

        A staged copy is rebuilt before the live object is replaced. This is a
        reference implementation with O(index size) staging memory, not a
        concurrent transaction or an incremental graph repair algorithm.
        """
        from copy import deepcopy
        points = matrix(points, self.d)
        ids = list(ids)
        if len(points) != len(ids) or any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
            raise ValueError("upsert needs one integer ID per vector")
        ids = [int(i) for i in ids]
        if len(set(ids)) != len(ids):
            raise ValueError("upsert IDs must be unique")
        if metadata is not None:
            metadata = list(metadata)
            if len(metadata) != len(ids):
                raise ValueError("upsert metadata length mismatch")
            metadata = [self.metadata_store._checked(value) for value in metadata]
        if not ids:
            return []
        staged = deepcopy(self)
        preserved = [self.metadata_store.get(i) or {} for i in ids]
        staged.delete([i for i in ids if i in staged.vectors])
        staged.add(points, ids)
        staged.add_metadata(preserved if metadata is None else metadata, ids)
        staged._revision = self.revision + 1
        staged.metadata_store.revision = self.metadata_store.revision + 1
        self.__dict__.clear()
        self.__dict__.update(staged.__dict__)
        return ids

    def search_exact(self, query, k=10, *, filters=None, budget=None):
        from .query import search_exact
        return search_exact(self, query, k, filters=filters, budget=budget)

    def search_report(self, query, k=10, **options):
        from .dispatch import search
        return search(self, query, k, **options)

    def compile_filter(self, expression):
        from .metadata import compile_filter
        return compile_filter(self, expression)

    def batch_search(self, queries, k=10, **params):
        return [self.search(query, k=k, **params) for query in matrix(queries, self.d)]

    def save(self, path):
        from .storage import save_index
        save_index(self, path)

    @classmethod
    def load(cls, path):
        from .storage import load_index
        obj = load_index(path)
        if cls is not Index and type(obj) is not cls:
            raise ValueError(f"checkpoint contains {type(obj).__name__}, not {cls.__name__}")
        return obj

    def _parameters(self):
        return {"d": self.d, "distance": self.distance.value, "seed": self.seed}

    def _dump_structure(self):
        return {}

    def _restore_structure(self, state):
        self._rebuild_structure()

    @abstractmethod
    def _rebuild_structure(self):
        raise NotImplementedError

    @abstractmethod
    def add(self, points, ids=None):
        raise NotImplementedError

    @abstractmethod
    def search(self, query, k=10, **params):
        raise NotImplementedError

"""IVF with seeded k-means++ and explicit coarse-list probing."""
from numbers import Integral
import numpy as np
from .index_base import Index, DistanceMetric, matrix, distance_values


class IVFIndex(Index):
    def __init__(self, d, nlist=100, nprobe=10, distance=DistanceMetric.L2, seed=42):
        super().__init__(d, distance, seed)
        if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 1 for v in (nlist, nprobe)):
            raise ValueError("nlist and nprobe must be positive integers")
        self.nlist, self.nprobe = int(nlist), int(nprobe)
        self.centroids = None
        self.inverted_lists = {}
        self.list_radii = {}

    @classmethod
    def build(cls, points, ids=None, *, kmeans_iter=20, **params):
        points = matrix(points)
        index = cls(points.shape[1], **params)
        points, ids = index._prepare_add(points, ids)
        if len(points):
            index.train(points, kmeans_iter)
            index.add(points, ids)
        return index

    def train(self, points, kmeans_iter=20):
        points = matrix(points, self.d)
        if not len(points) or self.vectors:
            raise ValueError("train needs a nonempty sample and an empty index")
        if not isinstance(kmeans_iter, Integral) or isinstance(kmeans_iter, bool) or kmeans_iter < 1:
            raise ValueError("kmeans_iter must be positive")
        values = points.copy()
        if self.distance == DistanceMetric.COSINE:
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            values = np.divide(values, norms, out=np.zeros_like(values), where=norms > 0)
        self.nlist = min(self.nlist, len(values))
        chosen = [int(self._rng.integers(len(values)))]
        minimum = distance_values(values[chosen[0]], values, self.distance)
        for _ in range(1, self.nlist):
            weights = minimum.copy()
            weights[chosen] = 0
            if weights.sum() <= 0:
                next_index = next(i for i in range(len(values)) if i not in chosen)
            else:
                next_index = int(self._rng.choice(len(values), p=weights / weights.sum()))
            chosen.append(next_index)
            minimum = np.minimum(minimum, distance_values(values[next_index], values, self.distance))
        centroids = values[chosen].copy()
        for _ in range(int(kmeans_iter)):
            distances = np.stack([distance_values(c, values, self.distance) for c in centroids], axis=1)
            assignments = distances.argmin(axis=1)
            updated = centroids.copy()
            for cluster in range(self.nlist):
                if np.any(assignments == cluster):
                    updated[cluster] = values[assignments == cluster].mean(axis=0)
            if self.distance == DistanceMetric.COSINE:
                norms = np.linalg.norm(updated, axis=1, keepdims=True)
                updated = np.divide(updated, norms, out=np.zeros_like(updated), where=norms > 0)
            if np.allclose(updated, centroids, rtol=0, atol=1e-8):
                centroids = updated
                break
            centroids = updated
        self.centroids = centroids
        self._rebuild_structure()
        self._revision += 1

    def _rebuild_structure(self):
        self.inverted_lists = {i: [] for i in range(self.nlist)}
        self.list_radii = {i: 0. for i in range(self.nlist)}
        if self.centroids is not None:
            for i, vector in self.vectors.items():
                cluster = int(distance_values(vector, self.centroids, self.distance).argmin())
                self.inverted_lists[cluster].append(i)
                self._update_radius(cluster, vector)

    def _update_radius(self, cluster, vector):
        radius = float(np.linalg.norm(vector - self.centroids[cluster]))
        scale = max(1., radius, float(np.linalg.norm(vector)), float(np.linalg.norm(self.centroids[cluster])))
        radius = np.nextafter(radius + 64 * np.finfo(float).eps * scale, np.inf)
        self.list_radii[cluster] = max(self.list_radii.get(cluster, 0.), float(radius))

    def begin_search(self, query, k=10, *, filters=None, nprobe=None):
        from .ivf_search import IVFCursor
        return IVFCursor(self, query, k, filters=filters, nprobe=nprobe)

    def search_budgeted(self, query, k=10, *, filters=None, budget=None, nprobe=None):
        return self.begin_search(query, k, filters=filters, nprobe=nprobe).advance(budget)

    def add(self, points, ids=None):
        points, ids = self._prepare_add(points, ids)
        if len(points) and self.centroids is None:
            self.train(points)
        for i, vector in zip(ids, points):
            self._store(i, vector)
            cluster = int(distance_values(vector, self.centroids, self.distance).argmin())
            self.inverted_lists[cluster].append(i)
            self._update_radius(cluster, vector)

    def search(self, query, k=10, *, nprobe=None, filters=None, hybrid_weight=None, ef_search=None):
        query, k = self._query(query, k)
        probes = self.nprobe if nprobe is None else nprobe
        if isinstance(probes, bool) or not isinstance(probes, Integral) or probes <= 0:
            raise ValueError("nprobe must be a positive integer")
        special = self._special_search(query, k, filters, hybrid_weight)
        if special is not None:
            return special
        if k == 0 or self.centroids is None:
            return []
        order = np.argsort(distance_values(query, self.centroids, self.distance), kind="stable")
        candidates = [i for cluster in order[:min(int(probes), self.nlist)]
                      for i in self.inverted_lists[int(cluster)]]
        return self._rank(query, candidates, k)

    def _parameters(self):
        return {**super()._parameters(), "nlist": self.nlist, "nprobe": self.nprobe}

    def _dump_structure(self):
        return {"centroids": None if self.centroids is None else self.centroids.tolist(),
                "rng": self._rng.bit_generator.state}

    def _restore_structure(self, state):
        self.centroids = None if state["centroids"] is None else matrix(state["centroids"], self.d)
        if (self.centroids is None and self.vectors) or (self.centroids is not None and len(self.centroids) != self.nlist):
            raise ValueError("invalid IVF centroids")
        self._rng.bit_generator.state = state["rng"]
        self._rebuild_structure()

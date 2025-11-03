"""
IVF (Inverted File Index) implementation with k-means coarse quantizer.

IVF partitions the dataset using k-means clustering and stores vectors
in inverted lists keyed by their nearest centroid. During search:
1. Find top-nprobe nearest centroids to query
2. Search only vectors in those centroids' inverted lists
3. Return top-k results

Based on Jégou et al. 2010 (Product Quantization paper) coarse quantizer approach.
Efficient for large datasets when nprobe << nlist.

Parameters:
    nlist: Number of centroids (coarse quantization)
    nprobe: Number of centroids to probe during search
"""

from typing import List, Optional, Dict, Tuple, Any
import numpy as np

from kairon.index_base import Index, DistanceMetric


class IVFIndex(Index):
    """
    Inverted File Index with k-means coarse quantizer.

    Construction:
    1. Run k-means to find nlist centroids
    2. Assign each vector to nearest centroid
    3. Store vectors in inverted lists (centroid_id -> list of vectors)

    Search:
    1. Find top-nprobe nearest centroids to query
    2. Search vectors in those lists
    3. Return top-k results
    """

    def __init__(
        self,
        d: int,
        nlist: int = 100,
        nprobe: int = 10,
        distance: DistanceMetric = DistanceMetric.L2,
        seed: int = 42,
    ):
        """
        Initialize empty IVF index.

        Args:
            d: Vector dimension
            nlist: Number of centroids
            nprobe: Number of centroids to probe during search
            distance: Distance metric
            seed: Random seed
        """
        super().__init__(d, distance, seed)
        self.nlist = nlist
        self.nprobe = nprobe
        
        # Coarse quantizer: centroids
        self.centroids: Optional[np.ndarray] = None  # Shape (nlist, d)
        
        # Inverted lists: centroid_id -> list of (vector_id, vector)
        self.inverted_lists: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        
        # Vectors: id -> vector (for reference)
        self.vectors: Dict[int, np.ndarray] = {}

    @classmethod
    def build(
        cls,
        points: np.ndarray,
        ids: Optional[List[int]] = None,
        *,
        nlist: int = 100,
        nprobe: int = 10,
        kmeans_iter: int = 20,
        distance: DistanceMetric = DistanceMetric.L2,
        seed: int = 42,
        **params,
    ) -> "IVFIndex":
        """
        Build IVF index from points.

        Construction algorithm:
        1. Run k-means++ initialization
        2. Run k-means iterations to refine centroids
        3. Assign vectors to nearest centroids
        4. Build inverted lists

        Args:
            points: Array of shape (n, d)
            ids: Optional list of IDs (default: range(n))
            nlist: Number of centroids
            nprobe: Number of centroids to probe
            kmeans_iter: Number of k-means iterations
            distance: Distance metric
            seed: Random seed

        Returns:
            Built IVF index
        """
        n, d = points.shape
        if ids is None:
            ids = list(range(n))

        index = cls(d, nlist, nprobe, distance, seed)

        # Run k-means to find centroids
        centroids = cls._kmeans_plusplus(points, nlist, index._rng, distance)
        centroids = cls._kmeans_iterations(points, centroids, kmeans_iter, distance)

        index.centroids = centroids

        # Assign vectors to centroids and build inverted lists
        for i, point in enumerate(points):
            vector_id = ids[i]
            index.vectors[vector_id] = point.copy()

            # Find nearest centroid
            centroid_id = cls._find_nearest_centroid(point, centroids, distance)
            
            if centroid_id not in index.inverted_lists:
                index.inverted_lists[centroid_id] = []
            index.inverted_lists[centroid_id].append((vector_id, point))

        index.ntotal = n
        return index

    @staticmethod
    def _kmeans_plusplus(
        points: np.ndarray, k: int, rng: np.random.RandomState, distance: DistanceMetric
    ) -> np.ndarray:
        """
        K-means++ initialization (better than random).

        Algorithm:
        1. Choose first centroid uniformly at random
        2. For each subsequent centroid, choose with probability
           proportional to squared distance to nearest existing centroid

        Args:
            points: Data points
            k: Number of centroids
            rng: Random number generator
            distance: Distance metric

        Returns:
            Array of centroids shape (k, d)
        """
        n, d = points.shape
        centroids = np.zeros((k, d), dtype=points.dtype)
        
        # Choose first centroid randomly
        first_idx = rng.randint(0, n)
        centroids[0] = points[first_idx]

        # Choose remaining centroids using k-means++ distribution
        for i in range(1, k):
            # Compute distances from all points to nearest centroid
            distances = np.zeros(n)
            for j in range(n):
                min_dist = float("inf")
                for c in range(i):
                    if distance == DistanceMetric.L2:
                        dist = np.sum((points[j] - centroids[c]) ** 2)
                    else:  # Cosine
                        dist = 1.0 - np.dot(points[j], centroids[c]) / (
                            np.linalg.norm(points[j]) * np.linalg.norm(centroids[c])
                        )
                    min_dist = min(min_dist, dist)
                distances[j] = min_dist

            # Sample proportional to squared distance
            probs = distances ** 2
            probs /= probs.sum()
            next_idx = rng.choice(n, p=probs)
            centroids[i] = points[next_idx]

        return centroids

    @staticmethod
    def _kmeans_iterations(
        points: np.ndarray,
        centroids: np.ndarray,
        max_iter: int,
        distance: DistanceMetric,
    ) -> np.nd.ndarray:
        """
        Run k-means iterations to refine centroids.

        Args:
            points: Data points
            centroids: Initial centroids
            max_iter: Maximum iterations
            distance: Distance metric

        Returns:
            Refined centroids
        """
        k, d = centroids.shape
        n = len(points)

        for iteration in range(max_iter):
            # Assign points to nearest centroids
            assignments = np.zeros(n, dtype=int)
            for i, point in enumerate(points):
                min_dist = float("inf")
                best_centroid = 0
                for c in range(k):
                    if distance == DistanceMetric.L2:
                        dist = np.sum((point - centroids[c]) ** 2)
                    else:  # Cosine
                        dist = 1.0 - np.dot(point, centroids[c]) / (
                            np.linalg.norm(point) * np.linalg.norm(centroids[c])
                        )
                    if dist < min_dist:
                        min_dist = dist
                        best_centroid = c
                assignments[i] = best_centroid

            # Update centroids
            new_centroids = np.zeros_like(centroids)
            counts = np.zeros(k)
            
            for i, point in enumerate(points):
                c = assignments[i]
                new_centroids[c] += point
                counts[c] += 1

            # Normalize (avoid division by zero)
            for c in range(k):
                if counts[c] > 0:
                    new_centroids[c] /= counts[c]
                else:
                    new_centroids[c] = centroids[c]  # Keep old if empty

            # Check convergence
            if np.allclose(centroids, new_centroids, atol=1e-6):
                break

            centroids = new_centroids

        return centroids

    @staticmethod
    def _find_nearest_centroid(
        point: np.ndarray, centroids: np.ndarray, distance: DistanceMetric
    ) -> int:
        """Find nearest centroid to a point."""
        min_dist = float("inf")
        best_id = 0

        for i, centroid in enumerate(centroids):
            if distance == DistanceMetric.L2:
                dist = np.sum((point - centroid) ** 2)
            else:  # Cosine
                dist = 1.0 - np.dot(point, centroid) / (
                    np.linalg.norm(point) * np.linalg.norm(centroid)
                )
            if dist < min_dist:
                min_dist = dist
                best_id = i

        return best_id

    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        filters: Optional[Dict[str, Any]] = None,
        ef_search: Optional[int] = None,
        nprobe: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """
        Search for k nearest neighbors.

        Algorithm:
        1. Find top-nprobe nearest centroids to query
        2. Search vectors in those centroids' inverted lists
        3. Return top-k results

        Args:
            query: Query vector of shape (d,)
            k: Number of neighbors to return
            nprobe: Override nprobe parameter (optional)

        Returns:
            List of (id, distance) tuples, sorted by distance
        """
        if self.centroids is None:
            return []

        if query.shape[0] != self.d:
            raise ValueError(f"Query dimension {query.shape[0]} != {self.d}")

        nprobe_use = nprobe if nprobe is not None else self.nprobe

        # Find top-nprobe nearest centroids
        centroid_dists = []
        for i, centroid in enumerate(self.centroids):
            dist = self._compute_distance(query, centroid)
            centroid_dists.append((i, dist))

        centroid_dists.sort(key=lambda x: x[1])
        probe_centroids = [cid for cid, _ in centroid_dists[:nprobe_use]]

        # Search vectors in probed lists
        candidates = []
        for centroid_id in probe_centroids:
            if centroid_id in self.inverted_lists:
                for vector_id, vector in self.inverted_lists[centroid_id]:
                    dist = self._compute_distance(query, vector)
                    candidates.append((vector_id, dist))

        # Sort and return top-k
        candidates.sort(key=lambda x: x[1])
        return candidates[:k]

    def add(self, points: np.ndarray, ids: Optional[List[int]] = None) -> None:
        """
        Add points incrementally.

        Note: Incremental addition doesn't update centroids.
        For production, periodically rebuild or use online k-means.

        Args:
            points: Array of shape (n, d)
            ids: Optional list of IDs
        """
        if self.centroids is None:
            raise ValueError("Cannot add points: centroids not initialized (build index first)")

        if ids is None:
            start_id = max(self.vectors.keys()) + 1 if self.vectors else 0
            ids = list(range(start_id, start_id + len(points)))

        for i, point in enumerate(points):
            vector_id = ids[i]
            self.vectors[vector_id] = point.copy()

            # Assign to nearest centroid
            centroid_id = self._find_nearest_centroid(point, self.centroids, self.distance)
            
            if centroid_id not in self.inverted_lists:
                self.inverted_lists[centroid_id] = []
            self.inverted_lists[centroid_id].append((vector_id, point))

        self.ntotal = len(self.vectors)

    def save(self, path: str) -> None:
        """Save index to disk (placeholder)."""
        raise NotImplementedError("IVF save/load not yet implemented")

    @classmethod
    def load(cls, path: str) -> "IVFIndex":
        """Load index from disk (placeholder)."""
        raise NotImplementedError("IVF save/load not yet implemented")

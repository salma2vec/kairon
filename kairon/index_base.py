"""
Base index interface and distance functions.

All index implementations must follow this API contract.
"""

from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from enum import Enum


class DistanceMetric(Enum):
    """Distance metric options."""

    L2 = "l2"  # Euclidean distance
    COSINE = "cosine"  # Cosine distance (1 - cosine similarity)


class Index(ABC):
    """
    Base class for all vector indices.

    All indices implement this interface, ensuring consistent API across
    different indexing strategies.
    """

    def __init__(self, d: int, distance: DistanceMetric = DistanceMetric.L2, seed: int = 42):
        """
        Initialize index.

        Args:
            d: Dimension of vectors
            distance: Distance metric to use
            seed: Random seed for reproducibility
        """
        self.d = d
        self.distance = distance
        self.seed = seed
        self.ntotal = 0
        self._rng = np.random.RandomState(seed)

    @classmethod
    @abstractmethod
    def build(
        cls,
        points: np.ndarray,
        ids: Optional[List[int]] = None,
        *,
        distance: DistanceMetric = DistanceMetric.L2,
        seed: int = 42,
        **params,
    ) -> "Index":
        """
        Build index from points.

        Args:
            points: Array of shape (n, d) containing vectors
            ids: Optional list of IDs for each point (default: range(n))
            distance: Distance metric
            seed: Random seed
            **params: Index-specific parameters

        Returns:
            Built index
        """
        raise NotImplementedError

    @abstractmethod
    def add(self, points: np.ndarray, ids: Optional[List[int]] = None) -> None:
        """
        Add points to index incrementally.

        Args:
            points: Array of shape (n, d)
            ids: Optional list of IDs
        """
        raise NotImplementedError

    @abstractmethod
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

        Args:
            query: Query vector of shape (d,)
            k: Number of neighbors to return
            filters: Optional metadata filters (dict of predicates)
            ef_search: HNSW-specific parameter (beam width)
            nprobe: IVF-specific parameter (number of lists to probe)

        Returns:
            List of (id, distance) tuples, sorted by distance
        """
        raise NotImplementedError

    def batch_search(
        self,
        queries: np.ndarray,
        k: int,
        *,
        filters: Optional[Dict[str, Any]] = None,
        ef_search: Optional[int] = None,
        nprobe: Optional[int] = None,
        nthreads: int = 1,
    ) -> List[List[Tuple[int, float]]]:
        """
        Batch search for multiple queries.

        Args:
            queries: Array of shape (n_queries, d)
            k: Number of neighbors per query
            filters: Optional metadata filters
            ef_search: HNSW-specific parameter
            nprobe: IVF-specific parameter
            nthreads: Number of threads (default: 1, single-threaded for now)

        Returns:
            List of results, each a list of (id, distance) tuples
        """
        return [self.search(q, k, filters=filters, ef_search=ef_search, nprobe=nprobe) for q in queries]

    @abstractmethod
    def save(self, path: str) -> None:
        """Save index to disk."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, path: str) -> "Index":
        """Load index from disk."""
        raise NotImplementedError

    def _compute_distance(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute distance between two vectors.

        Args:
            a: First vector
            b: Second vector

        Returns:
            Distance value (lower is closer)
        """
        if self.distance == DistanceMetric.L2:
            diff = a - b
            return float(np.dot(diff, diff))  # Squared L2 distance
        elif self.distance == DistanceMetric.COSINE:
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)
            if norm_a == 0 or norm_b == 0:
                return 1.0
            cosine_sim = np.dot(a, b) / (norm_a * norm_b)
            return float(1.0 - cosine_sim)
        else:
            raise ValueError(f"Unknown distance metric: {self.distance}")

    def _compute_distances(self, query: np.ndarray, points: np.ndarray) -> np.ndarray:
        """
        Compute distances from query to multiple points (vectorized).

        Args:
            query: Query vector of shape (d,)
            points: Points array of shape (n, d)

        Returns:
            Array of distances of shape (n,)
        """
        if self.distance == DistanceMetric.L2:
            diff = points - query
            return np.sum(diff * diff, axis=1)
        elif self.distance == DistanceMetric.COSINE:
            norms = np.linalg.norm(points, axis=1)
            query_norm = np.linalg.norm(query)
            if query_norm == 0:
                return np.ones(len(points))
            cosine_sims = np.dot(points, query) / (norms * query_norm)
            return 1.0 - cosine_sims
        else:
            raise ValueError(f"Unknown distance metric: {self.distance}")


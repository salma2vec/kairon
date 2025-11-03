"""
KD-Tree index implementation for low-dimensional nearest neighbor search.

KD-Tree is a space-partitioning data structure for organizing points in k-dimensional space.
This implementation uses:
- Median-split construction (O(n log n) bulk build)
- Variance-based split dimension selection (optional, better for skewed data)
- Branch-and-bound pruning for efficient search
- Leaf nodes store small point sets for exact comparison

Algorithm based on classical KD-tree construction (Friedman et al. 1977).
Good for dimensions < 10; performance degrades in high dimensions (curse of dimensionality).
"""

from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from enum import Enum

from kairon.index_base import Index, DistanceMetric


class SplitStrategy(Enum):
    """Strategy for choosing split dimension."""

    MEDIAN = "median"  # Cycle through dimensions (depth % d)
    VARIANCE = "variance"  # Choose dimension with highest variance


class KDNode:
    """Node in KD-tree."""

    def __init__(
        self,
        split_dim: Optional[int] = None,
        split_val: Optional[float] = None,
        left: Optional["KDNode"] = None,
        right: Optional["KDNode"] = None,
        points: Optional[List[Tuple[int, np.ndarray]]] = None,
    ):
        """
        Initialize KD-tree node.

        Args:
            split_dim: Dimension used for splitting (None for leaf)
            split_val: Split value (None for leaf)
            left: Left child (points with split_dim < split_val)
            right: Right child (points with split_dim >= split_val)
            points: Leaf node points [(id, vector), ...]
        """
        self.split_dim = split_dim
        self.split_val = split_val
        self.left = left
        self.right = right
        self.points = points  # Leaf nodes only
        self.bounds_min = None  # Bounding box for pruning
        self.bounds_max = None


class KDIndex(Index):
    """
    KD-Tree index for approximate nearest neighbor search.

    KD-Tree recursively partitions space by splitting along dimensions.
    Efficient for low-dimensional data (< 10 dims); suffers from curse of
    dimensionality in high dimensions.

    Parameters:
        leaf_size: Maximum points per leaf node (default: 10)
        split_strategy: How to choose split dimension (default: MEDIAN)
    """

    def __init__(
        self,
        d: int,
        leaf_size: int = 10,
        split_strategy: SplitStrategy = SplitStrategy.MEDIAN,
        distance: DistanceMetric = DistanceMetric.L2,
        seed: int = 42,
    ):
        """
        Initialize empty KD-tree index.

        Args:
            d: Vector dimension
            leaf_size: Max points per leaf
            split_strategy: Split dimension selection strategy
            distance: Distance metric
            seed: Random seed
        """
        super().__init__(d, distance, seed)
        self.leaf_size = leaf_size
        self.split_strategy = split_strategy
        self.root: Optional[KDNode] = None
        self.vectors: Dict[int, np.ndarray] = {}

    @classmethod
    def build(
        cls,
        points: np.ndarray,
        ids: Optional[List[int]] = None,
        *,
        leaf_size: int = 10,
        split_strategy: SplitStrategy = SplitStrategy.MEDIAN,
        distance: DistanceMetric = DistanceMetric.L2,
        seed: int = 42,
        **params,
    ) -> "KDIndex":
        """
        Build KD-tree from points.

        Construction:
        1. Recursively partition points by splitting along dimensions
        2. Choose split dimension by strategy (median cycling or variance)
        3. Split by median value to maintain balance
        4. Store points in leaf nodes when size <= leaf_size

        Args:
            points: Array of shape (n, d)
            ids: Optional list of IDs (default: range(n))
            leaf_size: Max points per leaf
            split_strategy: Split strategy
            distance: Distance metric
            seed: Random seed

        Returns:
            Built KD-tree index
        """
        n, d = points.shape
        if ids is None:
            ids = list(range(n))

        index = cls(d, leaf_size, split_strategy, distance, seed)

        # Store vectors
        for i, point in enumerate(points):
            index.vectors[ids[i]] = point.copy()

        # Build tree recursively
        point_list = [(ids[i], points[i]) for i in range(n)]
        index.root = cls._build_recursive(
            point_list, d, 0, leaf_size, split_strategy, index._rng
        )

        index.ntotal = n
        return index

    @staticmethod
    def _build_recursive(
        points: List[Tuple[int, np.ndarray]],
        d: int,
        depth: int,
        leaf_size: int,
        strategy: SplitStrategy,
        rng: np.random.RandomState,
    ) -> KDNode:
        """
        Recursively build KD-tree node.

        Args:
            points: List of (id, vector) tuples
            d: Vector dimension
            depth: Current depth in tree
            leaf_size: Max points per leaf
            strategy: Split strategy
            rng: Random number generator

        Returns:
            KDNode (root of subtree)
        """
        if len(points) <= leaf_size:
            # Leaf node: store points
            return KDNode(points=points)

        # Choose split dimension
        if strategy == SplitStrategy.MEDIAN:
            split_dim = depth % d
        elif strategy == SplitStrategy.VARIANCE:
            # Choose dimension with highest variance
            point_array = np.array([vec for _, vec in points])
            variances = np.var(point_array, axis=0)
            split_dim = int(np.argmax(variances))
        else:
            split_dim = depth % d

        # Find median value in split dimension
        values = [vec[split_dim] for _, vec in points]
        median_idx = len(values) // 2
        # Partial sort to find median (nth_element)
        sorted_indices = np.argsort(values)
        median_idx_sorted = sorted_indices[median_idx]
        split_val = values[median_idx_sorted]

        # Partition points
        left_points = []
        right_points = []

        for point_id, vec in points:
            if vec[split_dim] < split_val:
                left_points.append((point_id, vec))
            else:
                right_points.append((point_id, vec))

        # Handle edge case: all points on one side (avoid infinite recursion)
        if not left_points or not right_points:
            # Split by actual median index
            sorted_points = [points[i] for i in sorted_indices]
            mid = len(sorted_points) // 2
            left_points = sorted_points[:mid]
            right_points = sorted_points[mid:]
            split_val = sorted_points[mid][1][split_dim]

        # Recursively build children
        node = KDNode(split_dim=split_dim, split_val=split_val)
        node.left = KDIndex._build_recursive(
            left_points, d, depth + 1, leaf_size, strategy, rng
        )
        node.right = KDIndex._build_recursive(
            right_points, d, depth + 1, leaf_size, strategy, rng
        )

        # Compute bounding box for pruning
        point_array = np.array([vec for _, vec in points])
        node.bounds_min = np.min(point_array, axis=0)
        node.bounds_max = np.max(point_array, axis=0)

        return node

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
        Search for k nearest neighbors using branch-and-bound pruning.

        Algorithm:
        1. Traverse tree to find leaf containing query
        2. Check points in leaf and nearby leaves
        3. Use bounding boxes to prune branches
        4. Maintain priority queue of k best results

        Args:
            query: Query vector of shape (d,)
            k: Number of neighbors to return

        Returns:
            List of (id, distance) tuples, sorted by distance
        """
        if self.root is None:
            return []

        if query.shape[0] != self.d:
            raise ValueError(f"Query dimension {query.shape[0]} != {self.d}")

        import heapq

        # Priority queue: (-distance, id) for max-heap behavior
        # We want k smallest distances, so use negative for heap
        best_k: List[Tuple[float, int]] = []  # (neg_distance, id)

        def _search_recursive(node: KDNode) -> None:
            """Recursive search with branch-and-bound."""
            if node.points is not None:
                # Leaf node: check all points
                for point_id, vec in node.points:
                    dist = self._compute_distance(query, vec)

                    # Maintain k best
                    if len(best_k) < k:
                        heapq.heappush(best_k, (-dist, point_id))
                    elif dist < -best_k[0][0]:  # Better than worst
                        heapq.heapreplace(best_k, (-dist, point_id))
                return

            # Internal node: decide which child to explore first
            split_dim = node.split_dim
            split_val = node.split_val

            # Choose closer child first (greedy)
            if query[split_dim] < split_val:
                closer = node.left
                farther = node.right
            else:
                closer = node.right
                farther = node.left

            # Search closer child
            _search_recursive(closer)

            # Check if we need to search farther child (bounding box check)
            worst_dist = -best_k[0][0] if best_k else float("inf")
            if len(best_k) < k or self._bounding_box_distance(query, node, farther) < worst_dist:
                _search_recursive(farther)

        # Start search
        _search_recursive(self.root)

        # Convert to sorted list
        results = [(-neg_dist, point_id) for neg_dist, point_id in best_k]
        results.sort(key=lambda x: x[0])  # Sort by distance
        return [(point_id, dist) for dist, point_id in results]

    def _bounding_box_distance(self, query: np.ndarray, parent: KDNode, child: KDNode) -> float:
        """
        Compute minimum distance from query to child's bounding box.

        Used for branch-and-bound pruning: if distance to bounding box
        is greater than current worst candidate, skip child.

        Args:
            query: Query vector
            parent: Parent node (for context)
            child: Child node to check

        Returns:
            Minimum distance to bounding box
        """
        if child.bounds_min is None or child.bounds_max is None:
            return 0.0  # Leaf node, must check

        # Compute distance to hyperrectangle
        # For L2: sum of squared distances in each dimension
        dist_sq = 0.0
        for i in range(len(query)):
            if query[i] < child.bounds_min[i]:
                dist_sq += (query[i] - child.bounds_min[i]) ** 2
            elif query[i] > child.bounds_max[i]:
                dist_sq += (query[i] - child.bounds_max[i]) ** 2
            # Else: query is inside box in this dimension

        return dist_sq if self.distance == DistanceMetric.L2 else np.sqrt(dist_sq)

    def add(self, points: np.ndarray, ids: Optional[List[int]] = None) -> None:
        """
        Add points incrementally (rebuilds tree).

        Note: Efficient incremental KD-tree insertion is complex.
        For simplicity, we rebuild the tree. In production, use
        rebalancing or periodic rebuilds.

        Args:
            points: Array of shape (n, d)
            ids: Optional list of IDs
        """
        # Add vectors
        if ids is None:
            start_id = max(self.vectors.keys()) + 1 if self.vectors else 0
            ids = list(range(start_id, start_id + len(points)))

        for i, point in enumerate(points):
            self.vectors[ids[i]] = point.copy()

        # Rebuild tree (inefficient but correct)
        point_list = [(id, vec) for id, vec in self.vectors.items()]
        self.root = self._build_recursive(
            point_list,
            self.d,
            0,
            self.leaf_size,
            self.split_strategy,
            self._rng,
        )
        self.ntotal = len(self.vectors)

    def save(self, path: str) -> None:
        """Save index to disk (placeholder)."""
        raise NotImplementedError("KD-Tree save/load not yet implemented")

    @classmethod
    def load(cls, path: str) -> "KDIndex":
        """Load index from disk (placeholder)."""
        raise NotImplementedError("KD-Tree save/load not yet implemented")

"""
HNSW (Hierarchical Navigable Small World) index implementation.

Based on the algorithm described in:
Malkov, Y. A., & Yashunin, D. A. (2018). Efficient and robust approximate 
nearest neighbor search using Hierarchical Navigable Small World graphs.
IEEE transactions on pattern analysis and machine intelligence, 42(4), 824-836.

This implementation follows the paper's construction and search algorithms
closely, with clear variable names and extensive comments for pedagogy.
"""

from typing import List, Optional, Dict, Tuple, Any
import numpy as np
import heapq
from collections import defaultdict

from kairon.index_base import Index, DistanceMetric


class HNSWIndex(Index):
    """
    Hierarchical Navigable Small World index for approximate nearest neighbor search.

    HNSW builds a multi-layer graph where:
    - Upper layers contain fewer nodes and provide coarse navigation
    - Lower layers contain all nodes and provide fine-grained search
    - Random level assignment follows a negative exponential distribution
    - Neighbors are selected via greedy search with diversification

    Parameters:
        M: Maximum number of connections per node per layer (default: 16)
        ef_construct: Beam width during construction (default: 200)
        level_lambda: Parameter controlling level distribution (default: 1/ln(2))
        max_level: Maximum layer index (auto-calculated if None)
    """

    def __init__(
        self,
        d: int,
        M: int = 16,
        ef_construct: int = 200,
        level_lambda: float = 1.0 / np.log(2.0),
        max_level: Optional[int] = None,
        distance: DistanceMetric = DistanceMetric.L2,
        seed: int = 42,
    ):
        """
        Initialize empty HNSW index.

        Args:
            d: Vector dimension
            M: Maximum connections per node per layer
            ef_construct: Beam width for construction
            level_lambda: Level distribution parameter
            max_level: Maximum layer (auto if None)
            distance: Distance metric
            seed: Random seed
        """
        super().__init__(d, distance, seed)
        self.M = M
        self.ef_construct = ef_construct
        self.level_lambda = level_lambda

        # Graph structure: nodes[level][node_id] = list of neighbor node_ids
        self.nodes: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))

        # Vectors and metadata
        self.vectors: Dict[int, np.ndarray] = {}  # node_id -> vector
        self.node_levels: Dict[int, int] = {}  # node_id -> max level
        self.next_id = 0
        self.entry_point: Optional[int] = None  # Top-level entry point

        # Metadata store for filtering and hybrid search
        self.metadata_store = None  # Lazy initialization

        # Estimate max_level from expected data size if not provided
        # For now, we'll use a reasonable default
        self.max_level = max_level if max_level is not None else 10

    @classmethod
    def build(
        cls,
        points: np.ndarray,
        ids: Optional[List[int]] = None,
        *,
        M: int = 16,
        ef_construct: int = 200,
        level_lambda: float = 1.0 / np.log(2.0),
        max_level: Optional[int] = None,
        distance: DistanceMetric = DistanceMetric.L2,
        seed: int = 42,
        **params,
    ) -> "HNSWIndex":
        """
        Build HNSW index from points.

        Construction algorithm:
        1. For each point, assign random level using exponential distribution
        2. Find entry point by descending layers
        3. Greedily search to find M nearest neighbors at each level
        4. Create bidirectional edges
        5. Prune excess connections if needed

        Args:
            points: Array of shape (n, d)
            ids: Optional list of IDs
            M: Maximum connections per node
            ef_construct: Beam width during construction
            level_lambda: Level distribution parameter
            max_level: Maximum layer
            distance: Distance metric
            seed: Random seed
            **params: Ignored extra params

        Returns:
            Built HNSW index
        """
        n, d = points.shape
        if ids is None:
            ids = list(range(n))

        index = cls(d, M, ef_construct, level_lambda, max_level, distance, seed)

        # Insert all points one by one
        for i, point in enumerate(points):
            node_id = ids[i]
            index._insert_point(node_id, point)

        return index

    def _random_level(self) -> int:
        """
        Sample random level for new node using negative exponential distribution.

        P(level >= l) = exp(-l / lambda)
        This is similar to skip list level generation.

        Returns:
            Level index (0 = bottom layer)
        """
        level = 0
        while level < self.max_level and self._rng.random() < np.exp(-level / self.level_lambda):
            level += 1
        return level

    def _insert_point(self, node_id: int, vector: np.ndarray) -> None:
        """
        Insert a single point into the HNSW graph.

        Algorithm from Malkov & Yashunin 2018:
        1. Assign random level to node
        2. If first node, set as entry point
        3. Otherwise, search to find entry point starting from top layer
        4. For each level from top to bottom:
           a. Search for ef_construct candidates
           b. Select M nearest neighbors
           c. Create bidirectional edges
           d. Prune excess connections

        Args:
            node_id: Unique identifier for the node
            vector: Vector of shape (d,)
        """
        if vector.shape[0] != self.d:
            raise ValueError(f"Vector dimension {vector.shape[0]} != {self.d}")

        level = self._random_level()
        self.vectors[node_id] = vector.copy()
        self.node_levels[node_id] = level
        self.ntotal += 1

        # First node becomes entry point
        if self.entry_point is None:
            self.entry_point = node_id
            # Initialize node at all levels up to its assigned level
            for l in range(level + 1):
                self.nodes[l][node_id] = []
            return

        # Search for entry point starting from top layer
        current_level = max(self.nodes.keys()) if self.nodes else 0
        entry_candidates = [self.entry_point]

        # Greedy descent to find starting point at node's level
        # We search from top layer down to (level + 1) to find good entry
        for search_level in range(current_level, level, -1):
            if search_level in self.nodes and entry_candidates:
                entry_candidates = self._search_layer(
                    vector, entry_candidates, ef=1, level=search_level
                )

        # Now insert at each level from min(level, current_max) down to 0
        max_insert_level = min(level, current_level) if self.nodes else level

        for insert_level in range(max_insert_level, -1, -1):
            # Search for ef_construct candidates at this level
            candidates = self._search_layer(
                vector, entry_candidates, ef=self.ef_construct, level=insert_level
            )

            # Select M nearest neighbors (diversified)
            neighbors = self._select_neighbors(candidates, M=self.M)

            # Create bidirectional edges
            self.nodes[insert_level][node_id] = neighbors
            for neighbor_id in neighbors:
                self.nodes[insert_level][neighbor_id].append(node_id)
                # Prune neighbor's connections if it exceeds M
                if len(self.nodes[insert_level][neighbor_id]) > self.M:
                    self._prune_connections(
                        insert_level, neighbor_id, M=self.M
                    )

            # Update entry candidates for next (lower) level
            entry_candidates = candidates

        # Initialize node at levels above where we inserted (if any)
        for l in range(level + 1):
            if l not in self.nodes:
                continue
            if node_id not in self.nodes[l]:
                self.nodes[l][node_id] = []

    def _search_layer(
        self, query: np.ndarray, entry_points: List[int], ef: int, level: int
    ) -> List[int]:
        """
        Greedy beam search in a single layer.

        This implements the "greedy search" algorithm from the paper:
        - Start with entry points
        - Maintain a candidate set (priority queue)
        - Expand by visiting neighbors of closest unvisited nodes
        - Stop when we've explored ef candidates

        Args:
            query: Query vector
            entry_points: Starting node IDs
            ef: Beam width (exploration factor)
            level: Layer to search

        Returns:
            List of candidate node IDs, sorted by distance
        """
        if level not in self.nodes or not entry_points:
            return []

        # Priority queue: (distance, node_id)
        # We use negative distance for max-heap behavior (want closest = largest)
        candidates = []  # max-heap of (-distance, node_id)
        visited = set()
        dynamic_candidates = []  # all candidates we've considered

        # Initialize with entry points
        for ep in entry_points:
            if ep in self.nodes[level]:
                dist = self._compute_distance(query, self.vectors[ep])
                heapq.heappush(candidates, (-dist, ep))
                dynamic_candidates.append((dist, ep))
                visited.add(ep)

        # Beam search: expand closest unvisited node
        while candidates:
            neg_dist, current = heapq.heappop(candidates)
            current_dist = -neg_dist

            # Check if we should continue exploring from this node
            # Only expand if it's one of the current best ef candidates
            dynamic_candidates.sort()  # Sort by distance
            if len(dynamic_candidates) >= ef:
                worst_dist = dynamic_candidates[ef - 1][0]
                if current_dist > worst_dist:
                    break  # No need to expand further

            # Explore neighbors
            if current in self.nodes[level]:
                for neighbor_id in self.nodes[level][current]:
                    if neighbor_id not in visited:
                        visited.add(neighbor_id)
                        dist = self._compute_distance(query, self.vectors[neighbor_id])
                        heapq.heappush(candidates, (-dist, neighbor_id))
                        dynamic_candidates.append((dist, neighbor_id))

                        # Keep only top ef
                        dynamic_candidates.sort()
                        if len(dynamic_candidates) > ef:
                            dynamic_candidates = dynamic_candidates[:ef]

        # Return top ef candidates
        dynamic_candidates.sort()
        return [node_id for _, node_id in dynamic_candidates[:ef]]

    def _select_neighbors(self, candidates: List[int], M: int) -> List[int]:
        """
        Select M diverse neighbors from candidates using diversification heuristic.

        Implements Malkov's diversification: prefer neighbors that are not
        too close to already-selected ones. This improves graph connectivity
        and search performance by avoiding redundant connections.

        Algorithm:
        1. Select closest candidate (greedy start)
        2. For each remaining candidate, score by distance + diversity penalty
        3. Select candidate with best score, update diversity penalties
        4. Repeat until M neighbors selected

        Args:
            candidates: Candidate node IDs (sorted by distance)
            M: Maximum number of neighbors to select

        Returns:
            Selected neighbor IDs (at most M)
        """
        if len(candidates) <= M:
            return candidates

        # Diversification: avoid selecting neighbors that are very close to each other
        selected = []
        candidate_set = set(candidates)

        # Start with closest candidate
        if candidates:
            selected.append(candidates[0])

        # Greedily select remaining neighbors with diversity consideration
        while len(selected) < M and candidate_set:
            best_candidate = None
            best_score = float("-inf")

            current_vec = self.vectors[selected[0]]  # Use first selected as reference

            for candidate_id in candidate_set:
                if candidate_id in selected:
                    continue

                candidate_vec = self.vectors[candidate_id]
                dist_to_query = self._compute_distance(current_vec, candidate_vec)

                # Diversity penalty: prefer candidates far from already-selected
                min_dist_to_selected = float("inf")
                for selected_id in selected:
                    selected_vec = self.vectors[selected_id]
                    dist_to_selected = self._compute_distance(candidate_vec, selected_vec)
                    min_dist_to_selected = min(min_dist_to_selected, dist_to_selected)

                # Score: balance distance and diversity
                # Higher diversity (larger min_dist_to_selected) is better
                # Lower distance is better
                # Combine: score = diversity_weight * min_dist - dist_weight * dist_to_query
                diversity_weight = 0.3  # Tuned parameter
                dist_weight = 1.0
                score = diversity_weight * min_dist_to_selected - dist_weight * dist_to_query

                if score > best_score:
                    best_score = score
                    best_candidate = candidate_id

            if best_candidate is not None:
                selected.append(best_candidate)
                candidate_set.discard(best_candidate)
            else:
                break

        # Fallback: if diversification didn't find enough, add closest remaining
        remaining = sorted(
            [c for c in candidates if c not in selected],
            key=lambda cid: self._compute_distance(self.vectors[selected[0]], self.vectors[cid]),
        )[: M - len(selected)]
        selected.extend(remaining)

        return selected[:M]

    def _prune_connections(self, level: int, node_id: int, M: int) -> None:
        """
        Prune excess connections from a node to keep at most M.

        Simple heuristic: keep M closest neighbors.
        More sophisticated: use diversification to keep diverse neighbors.

        Args:
            level: Layer index
            node_id: Node to prune
            M: Target number of connections
        """
        if node_id not in self.nodes[level]:
            return

        neighbors = self.nodes[level][node_id]
        if len(neighbors) <= M:
            return

        # Compute distances from node to all neighbors
        node_vec = self.vectors[node_id]
        neighbor_dists = [
            (self._compute_distance(node_vec, self.vectors[nid]), nid)
            for nid in neighbors
        ]
        neighbor_dists.sort()

        # Keep M closest
        self.nodes[level][node_id] = [nid for _, nid in neighbor_dists[:M]]

    def add(self, points: np.ndarray, ids: Optional[List[int]] = None) -> None:
        """Add points incrementally to the index."""
        if ids is None:
            start_id = self.next_id
            ids = list(range(start_id, start_id + len(points)))
        self.next_id = max(ids) + 1 if ids else self.next_id

        for i, point in enumerate(points):
            node_id = ids[i]
            self._insert_point(node_id, point)

    def search(
        self,
        query: np.ndarray,
        k: int,
        *,
        filters: Optional[Dict[str, Any]] = None,
        ef_search: Optional[int] = None,
        nprobe: Optional[int] = None,
        hybrid_weight: Optional[float] = None,
    ) -> List[Tuple[int, float]]:
        """
        Search for k nearest neighbors with optional metadata filtering.

        Search algorithm:
        1. Start from entry point at top layer
        2. Greedily descend layers to find good starting point at layer 0
        3. Beam search at layer 0 with ef_search width
        4. Apply metadata filters if provided
        5. Return top k results (with hybrid scoring if enabled)

        Args:
            query: Query vector of shape (d,)
            k: Number of neighbors to return
            ef_search: Beam width (default: max(ef_construct, k * 2))
            filters: Optional metadata filter expression
            hybrid_weight: If provided (0-1), combine vector + metadata scores

        Returns:
            List of (id, distance) tuples, sorted by distance
        """
        if self.entry_point is None:
            return []

        if ef_search is None:
            ef_search = max(self.ef_construct, k * 2)

        if query.shape[0] != self.d:
            raise ValueError(f"Query dimension {query.shape[0]} != {self.d}")

        # Greedy descent from top layer
        current = self.entry_point
        current_level = max(self.nodes.keys()) if self.nodes else 0

        # Descend layers to find good entry point at layer 0
        for level in range(current_level, 0, -1):
            if level in self.nodes:
                candidates = self._search_layer(query, [current], ef=1, level=level)
                if candidates:
                    current = candidates[0]

        # Beam search at layer 0
        candidates = self._search_layer(query, [current], ef=ef_search, level=0)

        # Compute distances
        results = [
            (node_id, self._compute_distance(query, self.vectors[node_id]))
            for node_id in candidates
        ]

        # Apply metadata filtering if provided
        if filters and self.metadata_store:
            # Get filtered IDs
            candidate_ids = {node_id for node_id, _ in results}
            filtered_ids = self.metadata_store.filter_ids(filters, candidate_ids)
            
            # Keep only filtered results
            results = [(node_id, dist) for node_id, dist in results if node_id in filtered_ids]

        # Apply hybrid scoring if enabled
        if hybrid_weight is not None and self.metadata_store:
            from kairon.metadata import hybrid_score
            
            # For hybrid search, compute metadata scores
            # Simple heuristic: use timestamp recency or other metadata fields
            # In practice, users would provide custom scoring function
            scored_results = []
            for node_id, vector_dist in results:
                metadata = self.metadata_store.get(node_id) if self.metadata_store else None
                
                # Default metadata score: neutral (0.0)
                metadata_score = 0.0
                
                # Simple heuristic: if metadata has numeric score field, use it
                # Normalize to [0, 1] range
                if metadata and "score" in metadata:
                    raw_score = float(metadata["score"])
                    # Normalize assuming scores are in [0, 10] range
                    metadata_score = min(max(raw_score / 10.0, 0.0), 1.0)
                
                combined_score = hybrid_score(vector_dist, metadata_score, hybrid_weight)
                scored_results.append((node_id, combined_score))
            
            results = scored_results

        # Sort by distance/score and return top k
        results.sort(key=lambda x: x[1])
        return results[:k]

    def add_metadata(self, metadata_list: List[Dict[str, Any]], ids: Optional[List[int]] = None) -> None:
        """
        Add metadata for vectors in the index.

        Args:
            metadata_list: List of metadata dicts (one per vector)
            ids: Optional list of vector IDs (default: use existing order)
        """
        from kairon.metadata import MetadataStore

        if self.metadata_store is None:
            self.metadata_store = MetadataStore()

        if ids is None:
            ids = list(self.vectors.keys())[: len(metadata_list)]

        self.metadata_store.add_batch(ids, metadata_list)

    def save(self, path: str) -> None:
        """Save index to disk."""
        from kairon.storage import save_hnsw_index

        save_hnsw_index(self, path)

    @classmethod
    def load(cls, path: str) -> "HNSWIndex":
        """Load index from disk."""
        from kairon.storage import load_hnsw_index

        return load_hnsw_index(path)


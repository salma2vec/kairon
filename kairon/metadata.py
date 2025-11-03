"""
Metadata store and filtering system for hybrid search.

Implements efficient metadata storage with support for:
- Exact match, range, and prefix filtering
- Boolean predicate composition (AND, OR, NOT)
- Metadata-based scoring for hybrid search
- Persistable metadata index for fast filtering

Design: Store metadata as contiguous array of dicts keyed by vector ID.
Filter evaluation uses early termination where possible.
"""

from typing import Dict, List, Optional, Any, Set, Callable
import json
from collections import defaultdict


class MetadataStore:
    """
    Efficient metadata storage and filtering for vector indices.

    Stores metadata as ID -> dict mapping. Supports:
    - Exact match: {"field": {"eq": value}}
    - Range queries: {"field": {"gte": min, "lte": max}}
    - Prefix match: {"field": {"prefix": "str"}}
    - Boolean composition: {"and": [...], "or": [...], "not": {...}}
    """

    def __init__(self):
        """Initialize empty metadata store."""
        # Primary storage: id -> metadata dict
        self.metadata: Dict[int, Dict[str, Any]] = {}
        
        # Inverted indexes for fast filtering (field -> value -> set of ids)
        # Only maintained for exact match fields (categorical)
        self.inverted_index: Dict[str, Dict[Any, Set[int]]] = defaultdict(lambda: defaultdict(set))
        
        # Track which fields are indexed (for exact matches)
        self.indexed_fields: Set[str] = set()

    def add(self, id: int, metadata: Dict[str, Any]) -> None:
        """
        Add or update metadata for a vector ID.

        Args:
            id: Vector ID
            metadata: Metadata dict (may contain nested structures)
        """
        self.metadata[id] = metadata.copy()
        
        # Update inverted index for exact match fields
        for field, value in metadata.items():
            if isinstance(value, (str, int, float, bool)) and field in self.indexed_fields:
                # Remove from old value if updating
                # Add to new value
                self.inverted_index[field][value].add(id)

    def add_batch(self, ids: List[int], metadata_list: List[Dict[str, Any]]) -> None:
        """Add metadata for multiple IDs efficiently."""
        for id, metadata in zip(ids, metadata_list):
            self.add(id, metadata)

    def get(self, id: int) -> Optional[Dict[str, Any]]:
        """Get metadata for a vector ID."""
        return self.metadata.get(id)

    def filter_ids(self, filter_expr: Dict[str, Any], candidate_ids: Optional[Set[int]] = None) -> Set[int]:
        """
        Filter IDs matching the filter expression.

        Args:
            filter_expr: Filter expression (see FilterEvaluator for format)
            candidate_ids: Optional set of candidate IDs to filter (if None, check all)

        Returns:
            Set of IDs matching the filter
        """
        evaluator = FilterEvaluator(self.metadata, self.inverted_index)
        all_ids = set(self.metadata.keys()) if candidate_ids is None else candidate_ids
        return evaluator.evaluate(filter_expr, all_ids)

    def enable_indexing(self, field: str) -> None:
        """
        Enable inverted indexing for a field (for fast exact match queries).

        Note: Only rebuilds index for future adds. Existing entries not re-indexed.
        For production, call reindex_all() after enabling.

        Args:
            field: Field name to index
        """
        self.indexed_fields.add(field)
        
        # Build index for existing data
        for id, metadata in self.metadata.items():
            if field in metadata:
                value = metadata[field]
                if isinstance(value, (str, int, float, bool)):
                    self.inverted_index[field][value].add(id)

    def reindex_all(self) -> None:
        """Rebuild all inverted indexes from scratch."""
        self.inverted_index = defaultdict(lambda: defaultdict(set))
        for id, metadata in self.metadata.items():
            for field in self.indexed_fields:
                if field in metadata:
                    value = metadata[field]
                    if isinstance(value, (str, int, float, bool)):
                        self.inverted_index[field][value].add(id)

    def delete(self, id: int) -> None:
        """Remove metadata for a vector ID."""
        if id not in self.metadata:
            return
        
        # Remove from inverted indexes
        metadata = self.metadata[id]
        for field in self.indexed_fields:
            if field in metadata:
                value = metadata[field]
                if isinstance(value, (str, int, float, bool)) and field in self.inverted_index:
                    self.inverted_index[field][value].discard(id)
        
        del self.metadata[id]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata store to dict (for persistence)."""
        return {
            "metadata": self.metadata,
            "indexed_fields": list(self.indexed_fields),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MetadataStore":
        """Deserialize metadata store from dict."""
        store = cls()
        store.metadata = {int(k): v for k, v in data["metadata"].items()}
        store.indexed_fields = set(data.get("indexed_fields", []))
        store.reindex_all()
        return store


class FilterEvaluator:
    """
    Evaluates filter expressions against metadata.

    Supports:
    - Exact: {"field": {"eq": value}}
    - Range: {"field": {"gt": x, "gte": x, "lt": x, "lte": x}}
    - Prefix: {"field": {"prefix": "str"}}
    - Boolean: {"and": [exprs], "or": [exprs], "not": expr}
    """

    def __init__(self, metadata: Dict[int, Dict[str, Any]], inverted_index: Dict[str, Dict[Any, Set[int]]]):
        self.metadata = metadata
        self.inverted_index = inverted_index

    def evaluate(self, expr: Dict[str, Any], candidate_ids: Set[int]) -> Set[int]:
        """
        Evaluate filter expression and return matching IDs.

        Args:
            expr: Filter expression
            candidate_ids: Set of candidate IDs to evaluate

        Returns:
            Set of IDs matching the expression
        """
        if not expr:
            return candidate_ids

        # Boolean operators
        if "and" in expr:
            result = candidate_ids
            for sub_expr in expr["and"]:
                result = self.evaluate(sub_expr, result)
                if not result:  # Early termination
                    return set()
            return result

        if "or" in expr:
            result = set()
            for sub_expr in expr["or"]:
                result |= self.evaluate(sub_expr, candidate_ids)
            return result

        if "not" in expr:
            matched = self.evaluate(expr["not"], candidate_ids)
            return candidate_ids - matched

        # Field predicates: {"field": {"op": value}}
        # Multiple fields at top level are treated as AND
        result = candidate_ids
        for field, pred in expr.items():
            if isinstance(pred, dict):
                field_result = self._evaluate_field_predicate(field, pred, candidate_ids)
                result = result & field_result
            else:
                # Treat as exact match: {"field": value} -> {"field": {"eq": value}}
                field_result = self._evaluate_field_predicate(field, {"eq": pred}, candidate_ids)
                result = result & field_result
        
        return result

    def _evaluate_field_predicate(
        self, field: str, pred: Dict[str, Any], candidate_ids: Set[int]
    ) -> Set[int]:
        """Evaluate a single field predicate."""
        result = set()

        # Optimize exact match using inverted index if available
        if "eq" in pred and field in self.inverted_index:
            matching_ids = self.inverted_index[field].get(pred["eq"], set())
            return candidate_ids & matching_ids

        # Otherwise, scan candidates
        for id in candidate_ids:
            if id not in self.metadata:
                continue

            metadata = self.metadata[id]
            if field not in metadata:
                continue

            value = metadata[field]

            # Evaluate predicate - check all conditions
            matches = True
            if "eq" in pred:
                matches = matches and (value == pred["eq"])
            if "ne" in pred:
                matches = matches and (value != pred["ne"])
            if "gt" in pred and isinstance(value, (int, float)):
                matches = matches and (value > pred["gt"])
            if "gte" in pred and isinstance(value, (int, float)):
                matches = matches and (value >= pred["gte"])
            if "lt" in pred and isinstance(value, (int, float)):
                matches = matches and (value < pred["lt"])
            if "lte" in pred and isinstance(value, (int, float)):
                matches = matches and (value <= pred["lte"])
            if "prefix" in pred and isinstance(value, str):
                matches = matches and value.startswith(pred["prefix"])
            if "in" in pred:
                matches = matches and (value in pred["in"])
            
            if matches:
                result.add(id)

        return result


def hybrid_score(
    vector_dist: float,
    metadata_score: float,
    vector_weight: float = 0.7,
    normalize: bool = True,
) -> float:
    """
    Combine vector distance and metadata score into hybrid score.

    Args:
        vector_dist: Vector distance (lower is better)
        metadata_score: Metadata score (lower is better, 0-1 range if normalized)
        vector_weight: Weight for vector component (0-1)
        normalize: Whether to normalize metadata_score to 0-1 range

    Returns:
        Combined score (lower is better)

    Note: Assumes both metrics are in "lower is better" form.
    Linear combination: hybrid = w * vector_norm + (1-w) * metadata_norm
    """
    # Normalize metadata score if needed (assuming it's in 0-1 range or similar)
    if normalize:
        # Simple normalization: ensure in [0, 1]
        metadata_norm = max(0.0, min(1.0, metadata_score))
    else:
        metadata_norm = metadata_score

    # Normalize vector distance
    # Simple heuristic: assume distances are in reasonable range [0, 100]
    # In practice, normalize based on empirical distribution of distances
    vector_max = 100.0  # Conservative upper bound
    vector_norm = min(vector_dist / vector_max, 1.0) if vector_max > 0 else vector_dist

    combined = vector_weight * vector_norm + (1.0 - vector_weight) * metadata_norm
    return combined


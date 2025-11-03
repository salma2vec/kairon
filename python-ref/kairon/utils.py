"""
Utility functions for vector database operations.

Common helpers for validation, statistics, and performance profiling.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Any
from kairon.index_base import Index, DistanceMetric


def validate_vectors(vectors: np.ndarray, expected_dim: Optional[int] = None) -> None:
    """
    Validate vector array shape and properties.

    Args:
        vectors: Array of vectors
        expected_dim: Expected dimension (if None, inferred from first vector)

    Raises:
        ValueError: If validation fails
    """
    if not isinstance(vectors, np.ndarray):
        raise TypeError(f"Vectors must be numpy array, got {type(vectors)}")

    if vectors.ndim != 2:
        raise ValueError(f"Vectors must be 2D array (n, d), got shape {vectors.shape}")

    if len(vectors) == 0:
        raise ValueError("Vector array cannot be empty")

    if expected_dim is not None and vectors.shape[1] != expected_dim:
        raise ValueError(
            f"Expected dimension {expected_dim}, got {vectors.shape[1]}"
        )

    # Check for NaN/Inf
    if np.any(np.isnan(vectors)) or np.any(np.isinf(vectors)):
        raise ValueError("Vectors contain NaN or Inf values")


def compute_statistics(vectors: np.ndarray) -> Dict[str, Any]:
    """
    Compute statistics about a vector dataset.

    Useful for understanding data distribution and tuning parameters.

    Args:
        vectors: Array of shape (n, d)

    Returns:
        Dict with statistics: mean_norm, std_norm, sparsity, etc.
    """
    n, d = vectors.shape

    # Vector norms
    norms = np.linalg.norm(vectors, axis=1)
    mean_norm = float(np.mean(norms))
    std_norm = float(np.std(norms))

    # Sparsity (fraction of zeros)
    sparsity = float(np.sum(vectors == 0) / vectors.size)

    # Dimension-wise statistics
    dim_means = np.mean(vectors, axis=0)
    dim_stds = np.std(vectors, axis=0)

    return {
        "n": n,
        "d": d,
        "mean_norm": mean_norm,
        "std_norm": std_norm,
        "sparsity": sparsity,
        "dim_means": dim_means.tolist(),
        "dim_stds": dim_stds.tolist(),
    }


def evaluate_recall(
    index: Index,
    queries: np.ndarray,
    ground_truth: List[List[Tuple[int, float]]],
    k: int,
) -> Dict[str, float]:
    """
    Evaluate recall metrics for an index.

    Args:
        index: Index to evaluate
        queries: Query vectors
        ground_truth: List of true nearest neighbor results per query
        k: k value for recall@k

    Returns:
        Dict with recall@1, recall@k, and mean recall
    """
    recalls_at_1 = []
    recalls_at_k = []

    for i, query in enumerate(queries):
        results = index.search(query, k=k)
        result_ids = {id for id, _ in results}
        true_ids = {id for id, _ in ground_truth[i]}

        recall_at_1 = 1.0 if ground_truth[i] and results[0][0] == ground_truth[i][0][0] else 0.0
        recall_at_k = len(result_ids & true_ids) / len(true_ids) if true_ids else 0.0

        recalls_at_1.append(recall_at_1)
        recalls_at_k.append(recall_at_k)

    return {
        "recall@1": float(np.mean(recalls_at_1)),
        "recall@k": float(np.mean(recalls_at_k)),
        "recall@1_std": float(np.std(recalls_at_1)),
        "recall@k_std": float(np.std(recalls_at_k)),
    }


def batch_normalize(vectors: np.ndarray, norm: str = "l2") -> np.ndarray:
    """
    Normalize vectors in batch.

    Args:
        vectors: Array of shape (n, d)
        norm: Normalization type ("l2" or "cosine")

    Returns:
        Normalized vectors
    """
    if norm == "l2":
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0  # Avoid division by zero
        return vectors / norms
    else:
        raise ValueError(f"Unknown norm type: {norm}")


def estimate_index_size(
    n: int, d: int, index_type: str, **params
) -> Dict[str, int]:
    """
    Estimate memory size for an index before building.

    Useful for planning and resource allocation.

    Args:
        n: Number of vectors
        d: Vector dimension
        index_type: "hnsw", "kd", or "ivf"
        **params: Index-specific parameters

    Returns:
        Dict with size estimates in bytes
    """
    vector_size = n * d * 4  # float32 = 4 bytes

    if index_type == "hnsw":
        M = params.get("M", 16)
        # Graph edges: roughly n * M * 8 bytes (int64 IDs)
        graph_size = n * M * 8
        # Node levels: n * 4 bytes (int32)
        levels_size = n * 4
        total = vector_size + graph_size + levels_size
    elif index_type == "kd":
        # Tree nodes: roughly n nodes * 40 bytes overhead
        tree_size = n * 40
        total = vector_size + tree_size
    elif index_type == "ivf":
        nlist = params.get("nlist", 100)
        # Centroids: nlist * d * 4 bytes
        centroids_size = nlist * d * 4
        # Inverted lists: just pointers, negligible
        total = vector_size + centroids_size
    else:
        raise ValueError(f"Unknown index type: {index_type}")

    return {
        "vectors_bytes": vector_size,
        "index_structure_bytes": total - vector_size,
        "total_bytes": total,
        "total_mb": total / (1024 * 1024),
    }


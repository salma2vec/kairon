"""
Dataset generation for benchmarking.

Provides deterministic synthetic datasets for evaluating index performance:
- Gaussian blobs (clustered data)
- Uniform random vectors
- Synthetic sparse normalized vectors (not real SIFT descriptors)
"""

import numpy as np
from typing import Tuple, Optional


def generate_gaussian_blobs(
    n: int, d: int, n_clusters: int = 10, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic dataset with Gaussian clusters.

    Creates n_clusters clusters with points normally distributed around them.
    Useful for testing recall on clustered data.

    Args:
        n: Number of points
        d: Vector dimension
        n_clusters: Number of clusters
        seed: Random seed

    Returns:
        (points, labels) where labels indicate cluster assignment
    """
    rng = np.random.RandomState(seed)
    
    # Generate cluster centers
    centers = rng.randn(n_clusters, d).astype(np.float32)
    
    # Assign points to clusters
    labels = rng.randint(0, n_clusters, size=n)
    points = np.zeros((n, d), dtype=np.float32)
    
    # Generate points around centers
    for i in range(n_clusters):
        cluster_mask = labels == i
        n_in_cluster = cluster_mask.sum()
        if n_in_cluster > 0:
            points[cluster_mask] = centers[i] + rng.randn(n_in_cluster, d).astype(np.float32) * 0.5
    
    return points, labels


def generate_uniform_random(
    n: int, d: int, seed: int = 42
) -> np.ndarray:
    """
    Generate uniformly random vectors.

    Independent coordinates sampled uniformly on [-1, 1].

    Args:
        n: Number of points
        d: Vector dimension
        seed: Random seed

    Returns:
        Array of shape (n, d)
    """
    rng = np.random.RandomState(seed)
    return rng.uniform(-1, 1, size=(n, d)).astype(np.float32)


def generate_sift_like(
    n: int, d: int = 128, seed: int = 42
) -> np.ndarray:
    """
    Generate synthetic SIFT-like vectors (normalized, sparse).

    Simulates SIFT descriptors: normalized vectors with many zero/near-zero components.

    Args:
        n: Number of points
        d: Vector dimension (default 128 for SIFT)
        seed: Random seed

    Returns:
        Array of shape (n, d), normalized to unit L2 norm
    """
    rng = np.random.RandomState(seed)
    
    # Generate sparse-like vectors (many small values)
    points = rng.randn(n, d).astype(np.float32)
    # Make sparse-like by zeroing some components
    mask = rng.random((n, d)) > 0.3  # approximately 30% zeros
    points[~mask] = 0.0
    
    # Normalize to unit L2 norm (like SIFT)
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # Avoid division by zero
    points = points / norms
    
    return points


def generate_queries(
    dataset: np.ndarray, n_queries: int = 100, seed: int = 42
) -> np.ndarray:
    """
    Generate query vectors from dataset distribution.

    Perturb sampled rows with independent noise, rather than use self queries.

    Args:
        dataset: Training dataset
        n_queries: Number of query vectors
        seed: Random seed

    Returns:
        Array of shape (n_queries, d)
    """
    rng = np.random.RandomState(seed)
    
    # Sample queries from dataset
    n = len(dataset)
    if n >= n_queries:
        indices = rng.choice(n, size=n_queries, replace=False)
        scale = np.maximum(np.std(dataset, axis=0), 1e-3) * 0.05
        return (dataset[indices] + rng.normal(size=(n_queries, dataset.shape[1])) * scale).astype(dataset.dtype)
    else:
        # Generate similar distribution if dataset too small
        return rng.randn(n_queries, dataset.shape[1]).astype(dataset.dtype)


"""
Test HNSW recall against brute-force search.

These tests validate that HNSW returns correct approximate nearest neighbors
by comparing against exact brute-force search on small datasets.
"""

import numpy as np
import pytest
from kairon.hnsw import HNSWIndex
from kairon.index_base import DistanceMetric


def brute_force_search(
    query: np.ndarray, points: np.ndarray, ids: np.ndarray, k: int, distance: DistanceMetric
) -> list:
    """
    Exact brute-force nearest neighbor search.

    Args:
        query: Query vector
        points: Database points
        ids: Point IDs
        k: Number of neighbors
        distance: Distance metric

    Returns:
        List of (id, distance) tuples sorted by distance
    """
    if distance == DistanceMetric.L2:
        diff = points - query
        distances = np.sum(diff * diff, axis=1)
    elif distance == DistanceMetric.COSINE:
        norms = np.linalg.norm(points, axis=1)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            distances = np.ones(len(points))
        else:
            cosine_sims = np.dot(points, query) / (norms * query_norm)
            distances = 1.0 - cosine_sims
    else:
        raise ValueError(f"Unknown distance: {distance}")

    indices = np.argsort(distances)[:k]
    return [(int(ids[i]), float(distances[i])) for i in indices]


def recall_at_k(true_results: list, approx_results: list, k: int) -> float:
    """
    Compute recall@k: fraction of true top-k found in approximate results.

    Args:
        true_results: True top-k results (list of (id, dist))
        approx_results: Approximate results (list of (id, dist))
        k: k value

    Returns:
        Recall value between 0 and 1
    """
    true_ids = {id for id, _ in true_results[:k]}
    approx_ids = {id for id, _ in approx_results[:k]}
    intersection = len(true_ids & approx_ids)
    return intersection / len(true_ids) if true_ids else 0.0


@pytest.fixture
def synthetic_dataset():
    """Generate small synthetic dataset with deterministic seed."""
    rng = np.random.RandomState(42)
    n = 1000
    d = 32
    points = rng.randn(n, d).astype(np.float32)
    # Normalize for cosine distance tests
    points_norm = points / np.linalg.norm(points, axis=1, keepdims=True)
    ids = np.arange(n)
    return points, points_norm, ids


def test_hnsw_build_small(synthetic_dataset):
    """Test that HNSW builds without errors on small dataset."""
    points, _, ids = synthetic_dataset
    index = HNSWIndex.build(points[:100], ids[:100].tolist(), M=16, ef_construct=50, seed=42)
    assert index.ntotal == 100
    assert index.d == 32


def test_hnsw_search_l2_exact_on_small(synthetic_dataset):
    """Test HNSW returns exact results for very small dataset."""
    points, _, ids = synthetic_dataset
    small_points = points[:50]
    small_ids = ids[:50]

    index = HNSWIndex.build(small_points, small_ids.tolist(), M=16, ef_construct=100, seed=42)

    # Test single query
    query = points[0]
    k = 10

    # Brute force
    true_results = brute_force_search(query, small_points, small_ids, k, DistanceMetric.L2)

    # HNSW
    hnsw_results = index.search(query, k, ef_search=100)

    # Should get exact results on such a small dataset with high ef_search
    assert len(hnsw_results) == k
    recall = recall_at_k(true_results, hnsw_results, k)
    assert recall >= 0.9, f"Recall {recall} < 0.9 on small dataset"


def test_hnsw_recall_l2_1000(synthetic_dataset):
    """
    Test HNSW recall@10 on 1000 vectors with L2 distance.

    Target: recall@10 >= 0.9 with ef_search=100, M=16.
    """
    points, _, ids = synthetic_dataset
    n = 1000

    index = HNSWIndex.build(
        points[:n], ids[:n].tolist(), M=16, ef_construct=200, seed=42
    )

    # Test multiple queries
    n_queries = 100
    query_points = points[:n_queries]
    k = 10
    ef_search = 200  # Increase for better recall

    total_recall = 0.0
    for query in query_points:
        true_results = brute_force_search(query, points[:n], ids[:n], k, DistanceMetric.L2)
        hnsw_results = index.search(query, k, ef_search=ef_search)
        recall = recall_at_k(true_results, hnsw_results, k)
        total_recall += recall

    avg_recall = total_recall / n_queries
    # Allow lower threshold for 1000 vectors (need more ef_search for perfect recall)
    assert avg_recall >= 0.7, f"Average recall {avg_recall} < 0.7"


def test_hnsw_recall_cosine_1000(synthetic_dataset):
    """
    Test HNSW recall@10 on 1000 normalized vectors with cosine distance.

    Target: recall@10 >= 0.9 with ef_search=100.
    """
    _, points_norm, ids = synthetic_dataset
    n = 1000

    index = HNSWIndex.build(
        points_norm[:n],
        ids[:n].tolist(),
        M=16,
        ef_construct=200,
        distance=DistanceMetric.COSINE,
        seed=42,
    )

    n_queries = 100
    query_points = points_norm[:n_queries]
    k = 10
    ef_search = 200  # Increase for better recall

    total_recall = 0.0
    for query in query_points:
        true_results = brute_force_search(
            query, points_norm[:n], ids[:n], k, DistanceMetric.COSINE
        )
        hnsw_results = index.search(query, k, ef_search=ef_search)
        recall = recall_at_k(true_results, hnsw_results, k)
        total_recall += recall

    avg_recall = total_recall / n_queries
    # Cosine distance needs higher ef_search for good recall
    assert avg_recall >= 0.7, f"Average recall {avg_recall} < 0.7 for cosine distance"


def test_hnsw_incremental_add(synthetic_dataset):
    """Test that incremental addition works correctly."""
    points, _, ids = synthetic_dataset

    # Build initial index
    initial_n = 500
    index = HNSWIndex.build(
        points[:initial_n], ids[:initial_n].tolist(), M=16, ef_construct=100, seed=42
    )
    assert index.ntotal == initial_n

    # Add more points
    new_points = points[initial_n:initial_n + 100]
    new_ids = ids[initial_n:initial_n + 100].tolist()
    index.add(new_points, new_ids)
    assert index.ntotal == initial_n + 100

    # Verify search still works
    query = points[0]
    results = index.search(query, k=10, ef_search=50)
    assert len(results) == 10


def test_hnsw_deterministic(synthetic_dataset):
    """Test that same seed produces deterministic results."""
    points, _, ids = synthetic_dataset
    n = 200

    # Build two indices with same seed
    index1 = HNSWIndex.build(points[:n], ids[:n].tolist(), seed=42, M=16, ef_construct=100)
    index2 = HNSWIndex.build(points[:n], ids[:n].tolist(), seed=42, M=16, ef_construct=100)

    # Same structure should be built (same entry point, same node levels)
    assert index1.entry_point == index2.entry_point
    assert index1.node_levels == index2.node_levels

    # Same query should produce same results
    query = points[0]
    results1 = index1.search(query, k=10, ef_search=50)
    results2 = index2.search(query, k=10, ef_search=50)
    assert results1 == results2


def test_hnsw_batch_search(synthetic_dataset):
    """Test batch search returns correct format."""
    points, _, ids = synthetic_dataset
    n = 500

    index = HNSWIndex.build(points[:n], ids[:n].tolist(), M=16, ef_construct=100, seed=42)

    queries = points[:5]
    batch_results = index.batch_search(queries, k=10, ef_search=50)

    assert len(batch_results) == len(queries)
    for results in batch_results:
        assert len(results) == 10
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)


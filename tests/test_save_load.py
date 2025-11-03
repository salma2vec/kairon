"""
Test save/load functionality for indices.
"""

import numpy as np
import tempfile
import os
from kairon.hnsw import HNSWIndex
from kairon.index_base import DistanceMetric


def test_save_load_hnsw_basic():
    """Test basic save and load of HNSW index."""
    # Build small index
    rng = np.random.RandomState(42)
    points = rng.randn(100, 32).astype(np.float32)
    ids = list(range(100))

    index = HNSWIndex.build(points, ids=ids, M=16, ef_construct=50, seed=42)

    # Save and load
    with tempfile.NamedTemporaryFile(delete=False, suffix=".idx") as f:
        path = f.name

    try:
        index.save(path)
        loaded = HNSWIndex.load(path)

        # Verify structure
        assert loaded.d == index.d
        assert loaded.M == index.M
        assert loaded.ef_construct == index.ef_construct
        assert loaded.ntotal == index.ntotal
        assert loaded.entry_point == index.entry_point

        # Verify vectors
        assert len(loaded.vectors) == len(index.vectors)
        for id in index.vectors:
            np.testing.assert_array_equal(loaded.vectors[id], index.vectors[id])

        # Test search gives same results
        query = rng.randn(32).astype(np.float32)
        original_results = index.search(query, k=10, ef_search=50)
        loaded_results = loaded.search(query, k=10, ef_search=50)

        assert len(original_results) == len(loaded_results)
        # Results should match (same seed, deterministic)
        assert original_results == loaded_results

    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_save_load_hnsw_cosine():
    """Test save/load with cosine distance metric."""
    rng = np.random.RandomState(42)
    points = rng.randn(50, 16).astype(np.float32)
    # Normalize for cosine distance
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    points = points / norms

    index = HNSWIndex.build(
        points, distance=DistanceMetric.COSINE, M=16, ef_construct=50, seed=42
    )

    with tempfile.NamedTemporaryFile(delete=False, suffix=".idx") as f:
        path = f.name

    try:
        index.save(path)
        loaded = HNSWIndex.load(path)

        assert loaded.distance == DistanceMetric.COSINE
        assert loaded.distance == index.distance

        # Search should work
        query = rng.randn(16).astype(np.float32)
        query = query / np.linalg.norm(query)
        results = loaded.search(query, k=5, ef_search=30)
        assert len(results) == 5

    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_save_load_with_metadata():
    """Test save/load preserves metadata store."""
    from kairon.metadata import MetadataStore

    rng = np.random.RandomState(42)
    points = rng.randn(50, 16).astype(np.float32)

    index = HNSWIndex.build(points, M=16, ef_construct=50, seed=42)

    # Add metadata with deterministic assignment
    index.metadata_store = MetadataStore()
    for i in range(50):
        # Use deterministic pattern based on i
        severity_idx = (i * 7) % 3 + 1  # Deterministic but different pattern
        index.metadata_store.add(i, {"severity": f"P{severity_idx}", "id": i})

    with tempfile.NamedTemporaryFile(delete=False, suffix=".idx") as f:
        path = f.name

    try:
        index.save(path)
        loaded = HNSWIndex.load(path)

        # Metadata should be preserved
        assert loaded.metadata_store is not None
        # Check a few specific IDs
        assert loaded.metadata_store.get(0) is not None
        assert loaded.metadata_store.get(49) is not None
        assert "id" in loaded.metadata_store.get(0)
        assert "severity" in loaded.metadata_store.get(0)

    finally:
        if os.path.exists(path):
            os.unlink(path)


"""
Example: Using Kairon for incident/runbook search with metadata filtering.

Demonstrates:
- Building HNSW index with embeddings
- Adding metadata (severity, service, timestamp)
- Filtering by metadata predicates
- Hybrid search combining vector similarity + metadata
"""

import numpy as np

from kairon import HNSWIndex
from kairon.index_base import DistanceMetric


def main():
    # Simulate incident data with embeddings
    # In practice, you'd generate these with a real embedding model
    rng = np.random.RandomState(42)
    n_incidents = 1000
    dim = 128
    
    # Generate embeddings (simulating incident text embeddings)
    incident_embeddings = rng.randn(n_incidents, dim).astype(np.float32)
    
    # Normalize for cosine similarity
    norms = np.linalg.norm(incident_embeddings, axis=1, keepdims=True)
    incident_embeddings = incident_embeddings / norms
    
    # Build index
    print(f"Building HNSW index for {n_incidents} incidents...")
    index = HNSWIndex.build(
        incident_embeddings,
        ids=list(range(n_incidents)),
        M=16,
        ef_construct=200,
        distance=DistanceMetric.COSINE,
        seed=42,
    )
    
    # Add metadata
    print("Adding metadata...")
    metadata = []
    services = ["auth", "api", "database", "cache", "storage"]
    severities = ["P1", "P2", "P3"]
    
    for i in range(n_incidents):
        metadata.append({
            "severity": severities[i % len(severities)],
            "service": services[i % len(services)],
            "timestamp": 1680000000 + i * 3600,  # Simulated timestamps
            "incident_id": f"INC-{i:04d}",
        })
    
    index.add_metadata(metadata, ids=list(range(n_incidents)))
    
    # Enable indexing on categorical fields for fast filtering
    index.metadata_store.enable_indexing("severity")
    index.metadata_store.enable_indexing("service")
    
    # Example 1: Pure vector search
    print("\n=== Example 1: Pure Vector Search ===")
    query_vector = rng.randn(dim).astype(np.float32)
    query_vector = query_vector / np.linalg.norm(query_vector)
    
    results = index.search(query_vector, k=5, ef_search=100)
    print(f"Found {len(results)} results:")
    for i, (incident_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(incident_id)
        print(f"  {i}. {meta['incident_id']} (dist={dist:.4f}, "
              f"severity={meta['severity']}, service={meta['service']})")
    
    # Example 2: Filtered search (only P1 incidents)
    print("\n=== Example 2: Filtered Search (P1 only) ===")
    filters = {"severity": {"eq": "P1"}}
    results = index.search(query_vector, k=5, ef_search=100, filters=filters)
    print(f"Found {len(results)} P1 incidents:")
    for i, (incident_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(incident_id)
        print(f"  {i}. {meta['incident_id']} (dist={dist:.4f}, service={meta['service']})")
    
    # Example 3: Complex filter (AND condition)
    print("\n=== Example 3: Complex Filter (P1 AND auth service) ===")
    filters = {
        "and": [
            {"severity": {"eq": "P1"}},
            {"service": {"eq": "auth"}},
        ]
    }
    results = index.search(query_vector, k=5, ef_search=100, filters=filters)
    print(f"Found {len(results)} P1 auth incidents:")
    for i, (incident_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(incident_id)
        print(f"  {i}. {meta['incident_id']} (dist={dist:.4f})")
    
    # Example 4: Range filter (recent incidents)
    print("\n=== Example 4: Range Filter (recent incidents) ===")
    filters = {"timestamp": {"gte": 1680005000}}
    results = index.search(query_vector, k=5, ef_search=100, filters=filters)
    print(f"Found {len(results)} recent incidents:")
    for i, (incident_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(incident_id)
        print(f"  {i}. {meta['incident_id']} (dist={dist:.4f}, ts={meta['timestamp']})")
    
    # Example 5: Save and load
    print("\n=== Example 5: Persistence ===")
    index.save("models/incident_index.idx")
    print("Index saved to models/incident_index.idx")
    
    loaded = HNSWIndex.load("models/incident_index.idx")
    print("Index loaded successfully")
    
    # Verify it works
    results = loaded.search(query_vector, k=3, ef_search=50)
    print(f"Loaded index search returned {len(results)} results")


if __name__ == "__main__":
    main()


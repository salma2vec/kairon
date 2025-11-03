"""
Example: Basic vector database usage with metadata filtering and hybrid search.

Demonstrates:
- Building HNSW index with embeddings
- Adding metadata (tags, categories, timestamps)
- Filtering by metadata predicates
- Hybrid search combining vector similarity + metadata
"""

import numpy as np

from kairon import HNSWIndex
from kairon.index_base import DistanceMetric


def main():
    # Generate sample vectors (simulating document embeddings)
    # In practice, you'd generate these with a real embedding model
    rng = np.random.RandomState(42)
    n_documents = 1000
    dim = 128
    
    # Generate embeddings
    document_embeddings = rng.randn(n_documents, dim).astype(np.float32)
    
    # Normalize for cosine similarity
    norms = np.linalg.norm(document_embeddings, axis=1, keepdims=True)
    document_embeddings = document_embeddings / norms
    
    # Build index
    print(f"Building HNSW index for {n_documents} documents...")
    index = HNSWIndex.build(
        document_embeddings,
        ids=list(range(n_documents)),
        M=16,
        ef_construct=200,
        distance=DistanceMetric.COSINE,
        seed=42,
    )
    
    # Add metadata
    print("Adding metadata...")
    metadata = []
    categories = ["tech", "science", "arts", "sports", "news"]
    tags = ["important", "featured", "archive"]
    
    for i in range(n_documents):
        metadata.append({
            "category": categories[i % len(categories)],
            "tag": tags[i % len(tags)],
            "timestamp": 1680000000 + i * 3600,  # Simulated timestamps
            "doc_id": f"DOC-{i:04d}",
        })
    
    index.add_metadata(metadata, ids=list(range(n_documents)))
    
    # Enable indexing on categorical fields for fast filtering
    index.metadata_store.enable_indexing("category")
    index.metadata_store.enable_indexing("tag")
    
    # Example 1: Pure vector search
    print("\n=== Example 1: Pure Vector Search ===")
    query_vector = rng.randn(dim).astype(np.float32)
    query_vector = query_vector / np.linalg.norm(query_vector)
    
    results = index.search(query_vector, k=5, ef_search=100)
    print(f"Found {len(results)} results:")
    for i, (doc_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(doc_id)
        print(f"  {i}. {meta['doc_id']} (dist={dist:.4f}, "
              f"category={meta['category']}, tag={meta['tag']})")
    
    # Example 2: Filtered search (only tech category)
    print("\n=== Example 2: Filtered Search (tech category only) ===")
    filters = {"category": {"eq": "tech"}}
    results = index.search(query_vector, k=5, ef_search=100, filters=filters)
    print(f"Found {len(results)} tech documents:")
    for i, (doc_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(doc_id)
        print(f"  {i}. {meta['doc_id']} (dist={dist:.4f}, tag={meta['tag']})")
    
    # Example 3: Complex filter (AND condition)
    print("\n=== Example 3: Complex Filter (tech AND important) ===")
    filters = {
        "and": [
            {"category": {"eq": "tech"}},
            {"tag": {"eq": "important"}},
        ]
    }
    results = index.search(query_vector, k=5, ef_search=100, filters=filters)
    print(f"Found {len(results)} tech important documents:")
    for i, (doc_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(doc_id)
        print(f"  {i}. {meta['doc_id']} (dist={dist:.4f})")
    
    # Example 4: Range filter (recent documents)
    print("\n=== Example 4: Range Filter (recent documents) ===")
    filters = {"timestamp": {"gte": 1680005000}}
    results = index.search(query_vector, k=5, ef_search=100, filters=filters)
    print(f"Found {len(results)} recent documents:")
    for i, (doc_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(doc_id)
        print(f"  {i}. {meta['doc_id']} (dist={dist:.4f}, ts={meta['timestamp']})")
    
    # Example 5: Hybrid search
    print("\n=== Example 5: Hybrid Search ===")
    results = index.search(query_vector, k=5, ef_search=100, hybrid_weight=0.7)
    print(f"Found {len(results)} results (70% vector, 30% metadata):")
    for i, (doc_id, dist) in enumerate(results, 1):
        meta = index.metadata_store.get(doc_id)
        print(f"  {i}. {meta['doc_id']} (hybrid_score={dist:.4f})")
    
    # Example 6: Save and load
    print("\n=== Example 6: Persistence ===")
    index.save("models/document_index.idx")
    print("Index saved to models/document_index.idx")
    
    loaded = HNSWIndex.load("models/document_index.idx")
    print("Index loaded successfully")
    
    # Verify it works
    results = loaded.search(query_vector, k=3, ef_search=50)
    print(f"Loaded index search returned {len(results)} results")


if __name__ == "__main__":
    main()


# Kairon Design Document

## Overview

Kairon is a vector database implementation built from first principles with a focus on clarity, correctness, and practical features. This document describes the architecture, design decisions, and trade-offs.

## Core Architecture

### Index Abstraction

All indices implement the `Index` base class, providing a consistent API:
- `build()`: Construct index from points
- `add()`: Incremental insertion
- `search()`: k-nearest neighbor search
- `save()` / `load()`: Persistence
- Metadata filtering and hybrid search support

### Three Index Types

#### 1. HNSW (Hierarchical Navigable Small World)

**Algorithm**: Multi-layer graph structure from Malkov & Yashunin 2018.

**Strengths**:
- High recall with fast approximate search (O(log n) expected for high-dimensional data)
- Works well for dimensions 10-1000+
- Handles incremental updates efficiently

**Weaknesses**:
- Memory overhead (stores graph structure)
- Construction time O(n log n)
- Not ideal for very low dimensions (< 5)

**Parameters**:
- `M`: Max connections per node (higher = better recall, more memory)
- `ef_construct`: Beam width during construction (higher = better graph quality)
- `ef_search`: Beam width during search (higher = better recall, slower)

**Use Case**: General-purpose high-dimensional search (embeddings, feature vectors).

#### 2. KD-Tree

**Algorithm**: Recursive space partitioning by splitting along dimensions.

**Strengths**:
- Exact search possible for low dimensions
- Memory efficient (tree structure)
- Fast construction

**Weaknesses**:
- Suffers from curse of dimensionality (> 10 dims)
- Not ideal for high dimensions

**Parameters**:
- `leaf_size`: Points per leaf node (smaller = more precise, slower)
- `split_strategy`: MEDIAN (faster) or VARIANCE (better for skewed data)

**Use Case**: Low-dimensional data (< 10 dims), exact nearest neighbor needed.

#### 3. IVF (Inverted File Index)

**Algorithm**: Coarse quantization with k-means, inverted lists per centroid.

**Strengths**:
- Efficient for very large datasets
- Memory efficient (compressed representation possible)
- Fast when nprobe << nlist

**Weaknesses**:
- Requires training phase (k-means)
- Lower recall than HNSW for same compute budget
- Fixed centroids (less flexible for incremental updates)

**Parameters**:
- `nlist`: Number of centroids (more = better granularity, more memory)
- `nprobe`: Centroids to search (more = better recall, slower)

**Use Case**: Large-scale deployments (> 1M vectors), memory-constrained.

## Metadata and Hybrid Search

### Metadata Store

Lightweight key-value store attached to indices. Supports:
- Exact match filtering (`{"field": {"eq": value}}`)
- Range queries (`{"field": {"gte": min, "lte": max}}`)
- Boolean composition (AND, OR, NOT)
- Inverted indexing for fast categorical filters

### Filtering Strategies

1. **Post-filtering**: Search vector space first, then filter by metadata
   - Simple, always works
   - May return fewer than k results if filter is selective

2. **Pre-filtering**: Filter candidate set before vector search
   - Efficient for highly selective filters
   - Requires metadata indexes

Current implementation uses post-filtering for simplicity.

### Hybrid Search

Combines vector similarity and metadata scores via weighted linear combination:

```
hybrid_score = w * normalized_vector_distance + (1-w) * normalized_metadata_score
```

Where `w` is the vector weight (0-1). Both components are normalized to [0, 1] range. Higher w emphasizes semantic similarity; lower w emphasizes metadata relevance.

## Persistence Format

Versioned binary format:
1. Header (JSON): version, type, parameters
2. Vectors: numpy array serialization
3. Graph/Structure: index-specific format
4. Metadata: JSON serialization

Format is forward-compatible: older versions can be loaded (with compatibility checks).

## Performance Characteristics

### Construction Time

- HNSW: O(n log n), depends on M and ef_construct
- KD-Tree: O(n log n), fast for low dimensions
- IVF: O(n * nlist * iterations), dominated by k-means

### Search Time

- HNSW: O(log n) expected with high recall (ef_search dependent; actual depends on ef_search)
- KD-Tree: O(log n) average-case exact, degrades with dimension
- IVF: O(nprobe * avg_list_size), depends on data distribution and nprobe/nlist ratio

### Memory

- HNSW: O(n * M) for graph edges + O(n * d) for vectors
- KD-Tree: O(n) tree nodes + O(n * d) for vectors
- IVF: O(nlist * d) for centroids + O(n * d) for vectors

## Design Principles

1. **Correctness First**: All algorithms implement papers exactly (no shortcuts)
2. **Clarity**: Code is readable and pedagogical
3. **Determinism**: All operations use seeded RNG for reproducibility
4. **Testability**: Comprehensive tests with ground truth comparisons
5. **Extensibility**: Clean interfaces allow adding new index types

## Trade-offs

### Python Reference vs. Rust Core

Current implementation is pure Python for:
- Clarity and educational value
- Fast iteration
- Easy debugging

Production rewrite in Rust would provide:
- 10-100x speedup
- Better memory efficiency
- Thread-safe concurrent searches

### Accuracy vs. Speed

All indices expose accuracy/speed trade-offs via parameters:
- Higher recall → slower search (more exploration)
- Better graph quality → slower construction (more refinement)

Users tune based on workload requirements.

## Future Enhancements

1. **Product Quantization**: Compress vectors for IVF (memory reduction)
2. **Concurrent Search**: Thread-safe reads, lock-free operations
3. **Incremental K-means**: Online updates for IVF
4. **GPU Acceleration**: CUDA kernels for distance computation
5. **Distributed Indexes**: Sharding across multiple nodes


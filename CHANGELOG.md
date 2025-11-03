# Changelog

All notable changes to Kairon will be documented in this file.

## [0.1.0] - 2025-11-03

### Added
- **HNSW Index**: Multi-layer graph implementation with neighbor diversification
- **KD-Tree Index**: Recursive space partitioning for low-dimensional data
- **IVF Index**: Inverted File Index with k-means coarse quantization
- **Metadata Store**: Filtering system with boolean predicates (AND/OR/NOT)
- **Hybrid Search**: Weighted combination of vector similarity + metadata scores
- **Persistence**: Versioned save/load format for HNSW indices
- **Utilities**: Vector validation, statistics, visualization helpers
- **Comprehensive Tests**: Recall validation, integration tests, metadata filtering tests
- **Benchmark Harness**: Deterministic performance benchmarks with recall/QPS metrics
- **Documentation**: Design docs, tuning guide, API reference
- **Examples**: Usage examples demonstrating core functionality

### Features
- Deterministic operations (seeded RNG)
- Support for L2 and cosine distance metrics
- Inverted indexing for fast categorical filters
- Branch-and-bound pruning in KD-Tree
- Neighbor diversification in HNSW
- Metadata range queries and prefix matching

### Known Limitations
- KD-Tree and IVF save/load not yet implemented (placeholders)
- Hybrid search uses heuristic metadata scoring (extensible)
- Single-threaded search (GIL limits parallelism)




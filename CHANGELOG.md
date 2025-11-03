# Changelog

All notable changes to Kairon will be documented in this file.

## [0.1.0] - 2025-11-03

### Added
- **HNSW Index**: Full implementation with neighbor diversification heuristic
- **KD-Tree Index**: Reference implementation for low-dimensional data
- **IVF Index**: Inverted File Index with k-means++ initialization
- **Metadata Store**: Full filtering system with boolean logic (AND/OR/NOT)
- **Hybrid Search**: Combines vector similarity + metadata scores
- **Persistence**: Save/load for HNSW indices (versioned format)
- **Utilities**: Validation, statistics, visualization helpers
- **Comprehensive Tests**: Recall tests, integration tests, metadata tests
- **Benchmark Harness**: Deterministic benchmarks with recall/QPS metrics
- **Documentation**: DESIGN.md, TUNING.md, API.md
- **Examples**: Incident/runbook search demo
- **CI/CD**: Automated testing and auto-fix workflows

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




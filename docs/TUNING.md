# Kairon Tuning Guide

Practical guide for tuning Kairon indices for production workloads.

## HNSW Tuning

### Construction Parameters

**M (Max Connections)**
- **Range**: 4-64 (default: 16)
- **Higher M**: Better recall, more memory, slower construction
- **Lower M**: Faster construction, less memory, lower recall
- **Recommendation**: Start with 16, increase to 32 for high-recall requirements

**ef_construct (Construction Beam Width)**
- **Range**: 50-500 (default: 200)
- **Higher ef_construct**: Better graph quality, slower construction
- **Lower ef_construct**: Faster construction, potentially lower recall
- **Recommendation**: Use 200-400 for production, 100 for fast prototyping

### Search Parameters

**ef_search (Search Beam Width)**
- **Range**: k to 10*k (default: max(ef_construct, k*2))
- **Higher ef_search**: Better recall, slower search
- **Lower ef_search**: Faster search, lower recall
- **Trade-off**: Every 2x increase in ef_search ≈ 10-20% recall improvement, 2x slower

**Tuning Strategy**:
1. Start with ef_search = k * 2
2. Measure recall@k on validation set
3. If recall < 0.9, increase ef_search by 50%
4. Repeat until acceptable recall or latency target

### Memory Considerations

Memory usage ≈ n * (M * 8 bytes + d * 4 bytes) + overhead

Example: 1M vectors, d=128, M=16
- Vectors: 1M * 128 * 4 bytes = 512 MB
- Graph edges: 1M * 16 * 8 bytes ≈ 128 MB
- Total: ~640 MB + metadata

## KD-Tree Tuning

### When to Use

- **Dimensions**: < 10 (ideally < 5)
- **Use case**: Exact nearest neighbor needed
- **Not recommended**: High-dimensional embeddings

### Parameters

**leaf_size**
- **Range**: 1-50 (default: 10)
- **Smaller**: More precise, slower search
- **Larger**: Faster search, less precise
- **Recommendation**: 10 for balanced, 5 for precision, 20 for speed

**split_strategy**
- **MEDIAN**: Faster construction, works well for balanced data
- **VARIANCE**: Better for skewed/unbalanced distributions
- **Recommendation**: Start with MEDIAN, try VARIANCE if recall is poor

## IVF Tuning

### Construction Parameters

**nlist (Number of Centroids)**
- **Range**: sqrt(n) to n/10 (default: 100, adaptive per dataset)
- **Higher nlist**: Better granularity, more memory, slower training
- **Lower nlist**: Faster training, coarser quantization
- **Rule of thumb**: nlist ≈ sqrt(n) for balanced, up to n/10 for high recall

**kmeans_iter**
- **Range**: 10-50 (default: 20)
- **More iterations**: Better centroids, slower training
- **Fewer iterations**: Faster training, potentially worse clustering

### Search Parameters

**nprobe (Centroids to Probe)**
- **Range**: 1 to nlist (default: 10)
- **Higher nprobe**: Better recall, slower search
- **Lower nprobe**: Faster search, lower recall
- **Trade-off**: nprobe/nlist ratio controls accuracy/speed

**Tuning Strategy**:
1. Start with nprobe = 10
2. Measure recall, if low increase nprobe
3. Target: nprobe ≈ 0.1 * nlist for good balance

### Memory Considerations

Memory ≈ nlist * d * 4 bytes + n * d * 4 bytes

For large datasets, consider product quantization (PQ) for compression.

## Metadata Filtering Tuning

### Inverted Indexing

Enable indexing on frequently filtered fields:
```python
index.metadata_store.enable_indexing("severity")
index.metadata_store.enable_indexing("service")
```

**Trade-offs**:
- Faster exact match filters (O(1) lookup)
- Extra memory: ~(unique_values * avg_ids_per_value * 8 bytes)
- Only worth it if filtering is frequent

### Filter Selectivity

Highly selective filters (< 1% of data):
- Pre-filtering may be beneficial (future optimization)
- Post-filtering works but may return < k results

Non-selective filters (> 10% of data):
- Post-filtering is efficient
- Inverted indexing may not be worth memory cost

## Hybrid Search Tuning

### Vector Weight (w)

Controls balance between semantic similarity and metadata relevance:

**w = 0.7 (default)**: Semantic similarity primary
- Use when: Metadata is secondary signal (tagging, categorization)

**w = 0.5**: Balanced
- Use when: Both signals equally important

**w = 0.3**: Metadata primary
- Use when: Vector similarity is secondary (recent documents, popularity)

**Tuning**:
1. Start with w = 0.7
2. Measure relevance (user feedback, downstream metrics)
3. Adjust based on which signal users prefer

## Performance Targets

### Recall Goals

- **Production**: recall@10 ≥ 0.9, recall@1 ≥ 0.8
- **High-precision**: recall@10 ≥ 0.95, recall@1 ≥ 0.9
- **Fast/low-resource**: recall@10 ≥ 0.7 acceptable

### Latency Targets

- **Interactive**: < 10ms p95 (real-time search)
- **Batch**: < 100ms p95 (async processing)
- **Offline**: < 1s p95 (ETL pipelines)

### Throughput

- **Small scale**: > 1000 QPS per instance
- **Medium scale**: > 5000 QPS with optimizations
- **Large scale**: Shard across instances

## Troubleshooting

### Low Recall

**HNSW**:
- Increase ef_search
- Increase M (if memory allows)
- Check data quality (normalization, outliers)

**KD-Tree**:
- Decrease leaf_size
- Try VARIANCE split strategy
- Consider if dimension is too high

**IVF**:
- Increase nprobe
- Increase nlist
- Check centroid quality (more k-means iterations)

### Slow Search

**HNSW**:
- Decrease ef_search (accept lower recall)
- Check graph quality (increase ef_construct)

**KD-Tree**:
- Increase leaf_size
- Verify dimension is low enough

**IVF**:
- Decrease nprobe
- Check if nlist is too high (too many lists to probe)

### High Memory

- Reduce M (HNSW) or nlist (IVF)
- Use product quantization (IVF)
- Consider switching index type (KD-Tree more memory efficient)

## Workload-Specific Recommendations

### Semantic Search (Embeddings)
- **Index**: HNSW
- **Parameters**: M=16-32, ef_construct=200-400
- **Distance**: Cosine (for normalized embeddings)

### Time-Series Search
- **Index**: KD-Tree (if low-dim) or HNSW
- **Metadata**: Index timestamp field
- **Hybrid**: Low vector weight (w=0.3), boost recent items

### Large-Scale (>10M vectors)
- **Index**: IVF with PQ compression
- **Parameters**: nlist ≈ sqrt(n), nprobe ≈ 0.1 * nlist
- **Consider**: Sharding across multiple indices

### Low-Latency Requirements (<10ms)
- **Index**: HNSW
- **Parameters**: M=16, ef_search=k*2 (minimal)
- **Optimize**: Use Rust core (future), SIMD distance computation


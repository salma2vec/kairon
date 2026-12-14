# Measuring search tradeoffs

Use independent queries and an exact nearest-neighbor baseline. Report the dataset, dimension, seed, number of queries, k, build parameters and search parameters alongside recall and latency. A synthetic result is not a guarantee for embeddings from another distribution.

## HNSW

Increasing `M` allows more graph links and increases memory. Increasing `ef_construct` gives insertion a wider candidate beam. Increasing `ef_search` explores more candidates during search. Start with the defaults, then measure the recall/latency curve on held-out queries. There is no fixed percentage improvement per parameter increment.

## KD-tree

Both split strategies and all leaf sizes preserve exactness. Leaf size changes traversal overhead versus work within each leaf. High dimensions reduce bounding-box pruning, so exact search can approach a full scan. Cosine data containing zero vectors takes an explicit scan path.

## IVF

Tune `nlist` against the data distribution and training budget. Increase `nprobe` to visit more lists. `nprobe >= nlist` ranks every indexed vector and supplies an exact reference. A low probe count can return fewer than k results when selected lists contain few rows. Centroids are fixed after training; a distribution shift may require rebuilding a new index.

## Filters, hybrid ranking and memory

Filtered and hybrid queries use exact eligible-vector ranking. Do not compare their timings to an unfiltered ANN query without identifying that difference. Metadata scalar-field indexes can accelerate eligibility lookup but do not remove vector scoring cost.

Vectors use NumPy float64 internally; Python dictionaries, arrays and graph sets add overhead. Measure process memory for your workload. Product quantization, disk-resident search and concurrent mutation are outside the implementation.

```bash
python bench/run_bench.py --dataset gaussian --n 200 --dim 6 --n-queries 12 --seed 42
```

The harness fails if an index fails. It writes measured recall, build time and query latency to the selected JSON output path. Timing values depend on the machine and workload.


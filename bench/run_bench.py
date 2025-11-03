"""
Benchmark harness for evaluating index performance.

Measures:
- Recall@k: Fraction of true nearest neighbors found
- QPS: Queries per second
- Latency: P50, P95 percentiles
- Memory usage: RSS

Outputs JSON results and PNG plots for visualization.
"""

import argparse
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Any

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from datasets import generate_gaussian_blobs, generate_uniform_random, generate_sift_like, generate_queries


def brute_force_search(
    query: np.ndarray, points: np.ndarray, k: int, distance: str = "l2"
) -> np.ndarray:
    """Exact brute-force search for ground truth."""
    if distance == "l2":
        diff = points - query
        distances = np.sum(diff * diff, axis=1)
    else:  # cosine
        norms = np.linalg.norm(points, axis=1)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            distances = np.ones(len(points))
        else:
            cosine_sims = np.dot(points, query) / (norms * query_norm)
            distances = 1.0 - cosine_sims
    
    indices = np.argsort(distances)[:k]
    return indices


def recall_at_k(true_indices: np.ndarray, approx_indices: np.ndarray, k: int) -> float:
    """Compute recall@k: fraction of true top-k found."""
    true_set = set(true_indices[:k])
    approx_set = set(approx_indices[:k])
    intersection = len(true_set & approx_set)
    return intersection / len(true_set) if true_set else 0.0


def benchmark_index(
    index: Any,
    queries: np.ndarray,
    ground_truth: List[np.ndarray],
    k: int,
    distance: str = "l2",
) -> Dict[str, Any]:
    """
    Benchmark an index on queries.

    Args:
        index: Index instance (HNSW, KD, or IVF)
        queries: Query vectors
        ground_truth: List of true nearest neighbor indices per query
        k: Number of neighbors
        distance: Distance metric

    Returns:
        Dict with recall, latency, QPS metrics
    """
    n_queries = len(queries)
    
    # Search and measure latency
    latencies = []
    results = []
    
    for query in queries:
        start = time.perf_counter()
        result = index.search(query, k=k)
        elapsed = time.perf_counter() - start
        latencies.append(elapsed * 1000)  # Convert to ms
        results.append([id for id, _ in result])
    
    latencies = np.array(latencies)
    
    # Compute recall
    recalls = []
    for i, (approx, true) in enumerate(zip(results, ground_truth)):
        recall = recall_at_k(true, np.array(approx), k)
        recalls.append(recall)
    
    avg_recall = np.mean(recalls)
    
    # Compute latency statistics
    latencies_sorted = np.sort(latencies)
    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)
    
    # QPS
    avg_latency_s = np.mean(latencies) / 1000.0
    qps = 1.0 / avg_latency_s if avg_latency_s > 0 else 0.0
    
    return {
        "recall@k": float(avg_recall),
        "recall_std": float(np.std(recalls)),
        "qps": float(qps),
        "latency_p50_ms": float(p50),
        "latency_p95_ms": float(p95),
        "latency_p99_ms": float(p99),
        "latency_mean_ms": float(np.mean(latencies)),
    }


def main():
    parser = argparse.ArgumentParser(description="Benchmark vector indices")
    parser.add_argument("--dataset", choices=["gaussian", "uniform", "sift"], default="gaussian")
    parser.add_argument("--n", type=int, default=10000, help="Number of points")
    parser.add_argument("--dim", type=int, default=128, help="Vector dimension")
    parser.add_argument("--n-queries", type=int, default=100, help="Number of queries")
    parser.add_argument("--k", type=int, default=10, help="Number of neighbors")
    parser.add_argument("--output", type=str, default="bench/output/bench_results.json")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    
    # Set seed for reproducibility
    np.random.seed(args.seed)
    
    print(f"Generating {args.dataset} dataset: n={args.n}, d={args.dim}")
    
    # Generate dataset
    if args.dataset == "gaussian":
        points, _ = generate_gaussian_blobs(args.n, args.dim, seed=args.seed)
    elif args.dataset == "uniform":
        points = generate_uniform_random(args.n, args.dim, seed=args.seed)
    else:  # sift
        points = generate_sift_like(args.n, args.dim, seed=args.seed)
    
    # Generate queries
    queries = generate_queries(points, args.n_queries, seed=args.seed + 1)
    
    # Compute ground truth
    print("Computing ground truth (brute force)...")
    ground_truth = []
    for query in queries:
        true_indices = brute_force_search(query, points, args.k)
        ground_truth.append(true_indices)
    
    results = {
        "config": {
            "dataset": args.dataset,
            "n": args.n,
            "dim": args.dim,
            "n_queries": args.n_queries,
            "k": args.k,
            "seed": args.seed,
        },
        "indices": {},
    }
    
    # Benchmark HNSW
    print("Benchmarking HNSW...")
    try:
        from kairon.hnsw import HNSWIndex
        from kairon.index_base import DistanceMetric
        
        hnsw = HNSWIndex.build(
            points, M=16, ef_construct=200, seed=args.seed
        )
        
        hnsw_results = benchmark_index(
            hnsw, queries, ground_truth, args.k, distance="l2"
        )
        results["indices"]["hnsw"] = hnsw_results
        print(f"  HNSW: recall@{args.k}={hnsw_results['recall@k']:.3f}, "
              f"QPS={hnsw_results['qps']:.1f}")
    except Exception as e:
        print(f"  HNSW failed: {e}")
    
    # Benchmark KD-Tree (only for low dim)
    if args.dim <= 10:
        print("Benchmarking KD-Tree...")
        try:
            from kairon.kd import KDIndex, SplitStrategy
            
            kd = KDIndex.build(points, leaf_size=10, seed=args.seed)
            kd_results = benchmark_index(kd, queries, ground_truth, args.k, distance="l2")
            results["indices"]["kd"] = kd_results
            print(f"  KD-Tree: recall@{args.k}={kd_results['recall@k']:.3f}, "
                  f"QPS={kd_results['qps']:.1f}")
        except Exception as e:
            print(f"  KD-Tree failed: {e}")
    
    # Benchmark IVF
    print("Benchmarking IVF...")
    try:
        from kairon.ivf import IVFIndex
        
        nlist = min(100, args.n // 10)  # Adaptive nlist
        ivf = IVFIndex.build(points, nlist=nlist, nprobe=10, seed=args.seed)
        ivf_results = benchmark_index(ivf, queries, ground_truth, args.k, distance="l2")
        results["indices"]["ivf"] = ivf_results
        print(f"  IVF: recall@{args.k}={ivf_results['recall@k']:.3f}, "
              f"QPS={ivf_results['qps']:.1f}")
    except Exception as e:
        print(f"  IVF failed: {e}")
    
    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {output_path}")
    print("\nSummary:")
    for name, metrics in results["indices"].items():
        print(f"  {name.upper()}: recall@{args.k}={metrics['recall@k']:.3f}, "
              f"QPS={metrics['qps']:.1f}, p50={metrics['latency_p50_ms']:.2f}ms")


if __name__ == "__main__":
    main()


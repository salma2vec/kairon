"""Deterministic synthetic exact-oracle benchmark; index failures are fatal."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from datasets import generate_gaussian_blobs, generate_uniform_random, generate_sift_like, generate_queries
from kairon import HNSWIndex, KDIndex, IVFIndex


def brute_force_search(query, points, k, distance="l2"):
    if distance == "l2":
        distances = np.sum((points - query) ** 2, axis=1)
    else:
        denominator = np.linalg.norm(points, axis=1) * np.linalg.norm(query)
        similarity = np.divide(points @ query, denominator, out=np.zeros(len(points)), where=denominator > 0)
        distances = 1.0 - np.clip(similarity, -1, 1)
    return np.argsort(distances, kind="stable")[:k]


def recall_at_k(true_indices, approx_indices, k):
    expected = set(true_indices[:k])
    return len(expected & set(approx_indices[:k])) / len(expected) if expected else 1.0


def benchmark_index(index, queries, ground_truth, k, distance="l2"):
    times, recalls = [], []
    for query, expected in zip(queries, ground_truth):
        start = time.perf_counter()
        actual = index.search(query, k=k)
        times.append((time.perf_counter() - start) * 1000)
        recalls.append(recall_at_k(expected, [i for i, _ in actual], k))
    return {"recall@k": float(np.mean(recalls)), "recall_std": float(np.std(recalls)),
            "qps": 1000.0 / float(np.mean(times)),
            "latency_p50_ms": float(np.percentile(times, 50)),
            "latency_p95_ms": float(np.percentile(times, 95)),
            "latency_p99_ms": float(np.percentile(times, 99)),
            "latency_mean_ms": float(np.mean(times))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["gaussian", "uniform", "sift"], default="gaussian")
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--n-queries", type=int, default=100)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", default="bench/output/bench_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.n, args.dim, args.n_queries, args.k) < 1:
        parser.error("sample sizes, dimensions and k must be positive")
    if args.dataset == "gaussian":
        points, _ = generate_gaussian_blobs(args.n, args.dim, seed=args.seed)
    elif args.dataset == "uniform":
        points = generate_uniform_random(args.n, args.dim, seed=args.seed)
    else:
        points = generate_sift_like(args.n, args.dim, seed=args.seed)
    queries = generate_queries(points, args.n_queries, seed=args.seed + 1)
    ground_truth = [brute_force_search(query, points, args.k) for query in queries]
    configs = [("hnsw", HNSWIndex, {"M": 16, "ef_construct": 200})]
    if args.dim <= 10:
        configs.append(("kd", KDIndex, {"leaf_size": 10}))
    configs.append(("ivf", IVFIndex, {"nlist": max(1, min(100, args.n // 10)), "nprobe": 10}))
    result = {"config": vars(args).copy(), "indices": {},
              "scope": "Synthetic CPU reference; all vectors and index structures reside in memory."}
    result["config"]["query_generation"] = "seeded perturbations of independently sampled indexed rows"
    for name, kind, params in configs:
        start = time.perf_counter()
        index = kind.build(points, seed=args.seed, **params)
        build_ms = (time.perf_counter() - start) * 1000
        report = benchmark_index(index, queries, ground_truth, args.k)
        report.update({"build_ms": build_ms, "parameters": params})
        result["indices"][name] = report
        if name == "kd" and report["recall@k"] != 1.0:
            raise AssertionError("KD-tree must match the exact baseline")
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


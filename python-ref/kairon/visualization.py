"""
Visualization utilities for vector database analysis.

Simple plotting helpers for understanding index structure and performance.
"""

try:
    import matplotlib.pyplot as plt
    import matplotlib
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

import numpy as np
from typing import List, Dict, Any, Optional


def plot_recall_curve(
    recalls: List[float],
    ks: List[int],
    save_path: Optional[str] = None,
) -> None:
    """
    Plot recall@k curve.

    Args:
        recalls: List of recall values
        ks: List of k values
        save_path: Optional path to save figure
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib required for visualization")

    plt.figure(figsize=(8, 6))
    plt.plot(ks, recalls, marker="o", linewidth=2, markersize=6)
    plt.xlabel("k", fontsize=12)
    plt.ylabel("Recall@k", fontsize=12)
    plt.title("Recall vs k", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def plot_performance_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = "recall@k",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot performance comparison across different indices or configurations.

    Args:
        results: Dict mapping index names to metrics
        metric: Metric to plot (e.g., "recall@k", "qps")
        save_path: Optional path to save figure
    """
    if not HAS_MATPLOTLIB:
        raise ImportError("matplotlib required for visualization")

    names = list(results.keys())
    values = [results[name].get(metric, 0.0) for name in names]

    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, values, alpha=0.7)
    plt.xlabel("Index Type", fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.title(f"Performance Comparison: {metric}", fontsize=14)
    plt.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height,
            f"{val:.3f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


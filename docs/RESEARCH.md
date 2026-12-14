# Filtered search research contract

The extension studies how much search work a filtered query needs. A distance
budget bounds counted point/centroid evaluations, not latency or recall. Exact
results require exhaustive eligible scoring or a valid pruning condition;
stopping at a work limit returns an explicit partial status.

[Li et al. (2025)](https://arxiv.org/abs/2508.16263) motivate separate tests for
selectivity, entry points and filter costs. [E2E (2026)](https://arxiv.org/abs/2602.06721)
uses filter-aware probing signals for adaptive termination. Kairon's experiments
will expose these signals and compare bounded policies; they do not reproduce
E2E's learned cost model or its reported performance.

[Quake (OSDI 2025)](https://www.usenix.org/conference/osdi25/presentation/mohoney)
motivates testing changed distributions and updates. All results here concern
the in-process NumPy implementations and the explicitly retained workload.

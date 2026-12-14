# Kairon

Vector search whose work and stopping conditions can be inspected: HNSW,
KD-tree and IVF in Python + NumPy, with external integer IDs and JSON metadata.

The bounded query API counts point and centroid distances separately from graph
or list expansions. Graph cursors resume without repeating distance work;
optional two-hop traversal prioritizes matching neighbors while retaining
nonmatching bridges. IVF uses coarse lists + conservative Euclidean ball bounds.
Every report says `exact`, `approximate` or `budget_exhausted`. An exact status
requires exhaustive eligible scoring or a valid pruning condition.

Compiled predicates expose selectivity and metadata work. The dispatcher chooses
an eligible scan, graph traversal or IVF. Empirical budget policies retain their
calibration queries, reject overlapping audit queries and bind to a fingerprint
of the vectors, metadata and topology. They do not guarantee future-query recall.

## Run

Python 3.10+; NumPy is the only runtime dependency.

```bash
python -m pip install -e . pytest
python -m pytest -q
python examples/basic_demo.py
python -m kairon benchmark --output benchmarks/new-run
```

`build`, `query`, `calibrate` and `audit` accept JSON files. See the
[bounded-search guide](docs/BOUNDED_SEARCH.md) for API and CLI examples.

## Evidence and scope

The [retained panel](benchmarks/filtered_lifecycle_v1/README.md) contains 576
synthetic query runs across selectivity, query correlation, upsert, deletion and
reopening. It records no disagreement between an exact report and an independent
oracle, and no distance-budget violation. At 64 distances, IVF averages 0.946
recall@5 across its 48 cases; the minimum is 0.6. These are small CPU experiments,
not production latency claims.

Indexes reside in RAM. Atomic upserts stage a complete copy; HNSW deletion and
KD-tree updates rebuild structures. Checkpoints use versioned JSON + content
fingerprints. Legacy `search` keeps its exact filtered behavior.

[Research sources](docs/RESEARCH.md) / [Design](docs/DESIGN.md) /
[API quick start](docs/QUICKSTART.md) / [MIT license](LICENSE).

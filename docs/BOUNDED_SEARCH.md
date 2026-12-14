# Bounded filtered search

```python
from kairon import HNSWIndex, SearchBudget

index = HNSWIndex.build([[0., 0.], [2., 2.], [4., 4.]], ids=[41, 17, 93])
index.add_metadata([{'tenant': 'a'}, {'tenant': 'b'}, {'tenant': 'a'}])
index.metadata_store.enable_indexing('tenant')
plan = index.compile_filter({'tenant': 'a'})
report = index.search_report([1., 1.], 2, filters=plan,
                             budget=SearchBudget(max_distances=2))
assert report.exact
cursor = index.begin_search([1., 1.], 2, filters=plan, bridge_mode='two_hop')
partial = cursor.advance(SearchBudget(max_distances=1))
complete = cursor.advance(SearchBudget(max_distances=3))
```

Budgets are cumulative. Raising a cursor budget resumes pending work; it does
not repeat completed vector or centroid distances. Expansion limits count graph
adjacency and IVF-list visits, including two-hop bridge probes. Metadata matching,
index hashing, graph bookkeeping and Python overhead are outside these work
limits, so they are not latency limits. Reports include metadata rows and posting
lookups separately when using the dispatcher.

`exact` means the returned ranking is exhaustive or bounded by conservative L2
list exclusion. `budget_exhausted` means work remains. `approximate` means a
restricted graph/list traversal finished without proving the full ranking.
Disconnected graph components never imply global exactness. Cosine IVF cannot
use the Euclidean ball bound and requires complete eligible scoring for exactness.
L2 uses squared distances; ties use external integer IDs.

Mutation through public APIs invalidates existing filter plans and cursors.
`upsert(vectors, ids, metadata=None)` validates a whole batch and stages a complete
copy before replacing the live state. Omitted metadata preserves old values.
It is atomic within this single-process API, not a concurrent database transaction.
Version-2 checkpoints verify content fingerprints and preserve revision counters;
version-1 checkpoints remain readable. Direct edits to internal dictionaries are
unsupported. Persisted content hashes detect accidental corruption, not an
adversary who can recompute a hash.

## JSON CLI

A corpus file is `{"vectors":[[0.],[2.]],"ids":[41,17]}`. A query file is
`[{"id":"q1","query":[1.],"k":1,"filters":{}}]`.

```bash
python -m kairon build corpus.json --kind hnsw --output index.json
python -m kairon query index.json queries.json --strategy graph --max-distances 32
python -m kairon calibrate index.json calibration.json --budgets 8 32 128 --target-recall 0.9 --output policy.json
python -m kairon audit index.json heldout.json --policy policy.json --output audit.json
```

Audit IDs and query/filter/k payloads must be disjoint from calibration. The
smallest tested budget meeting the target on every calibration query is selected;
all tested outcomes are retained. Held-out failures remain visible. No query
independence, confidence or future recall guarantee is inferred. Fingerprint
verification costs O(index size) and deliberately favors auditability over speed.
Inputs are capped at 32 MiB and reject duplicate JSON keys. CLI exit 2 means
invalid input; successful partial searches exit 0 with an explicit report status.

## Reproduction

`python -m kairon benchmark --output benchmarks/new-run` writes the source hashes,
seed, query records, per-phase index fingerprints, all 576 result/oracle/work
rows, aggregate CSV and calibration/audit records. The output directory must be
new or empty. Source hashes refer to the version used for that run; CLI/docs added
after the original retained run do not retroactively change its source manifest.

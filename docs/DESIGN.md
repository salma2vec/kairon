# Design

Kairon separates shared data contracts from three search algorithms. `Index` owns external-ID validation, vector copies, metadata, exact ranking, deletion and persistence entry points. Every index stores full floating-point vectors in memory.

## Algorithms

HNSW assigns exponentially distributed levels from a seeded NumPy generator. Insertion descends greedily through upper layers, explores an `ef_construct` candidate beam, selects diverse neighbors and prunes adjacency lists. The degree bound is `M` on upper layers and `2*M` on layer zero. Search descends the graph and uses an `ef_search` beam at layer zero. It does not scan all vectors for an ordinary unfiltered query. This is a reference implementation, not a claim of exact equivalence to every optimization in an external HNSW library.

The KD-tree recursively partitions vectors at a median. The split dimension uses either range or variance. Search orders child bounding boxes by their distance lower bound and prunes boxes that cannot improve the current top-k. Leaf size affects work, not exactness. Cosine search uses normalized coordinates; if a query or indexed vector is zero, it uses the documented exact fallback.

IVF trains coarse centroids with k-means++ initialization, then stores external IDs in lists assigned to their nearest centroid. Cosine training normalizes vectors and centroid means. Search probes the requested nearest lists and ranks their vectors. The effective list count is capped by the number of training rows. Identical samples are handled without dividing by zero. `train()` fits an empty index; `build()` and the first `add()` also insert their rows.

## Metadata and mutation

Metadata is copied on entry and retrieval. Enabled scalar-field indexes remove previous values on update. Filter syntax is validated before evaluation. Filtering and hybrid scoring take an explicit exact path, because an ANN candidate set cannot guarantee enough matches for selective predicates.

External IDs do not refer to array offsets. Duplicate IDs within a batch or against existing vectors are rejected before insertion. Physical deletion removes vectors and metadata, then rebuilds the algorithm's structure. For HNSW this is expensive but avoids dangling links and search through deleted nodes.

## Checkpoints

A checkpoint contains a format marker, version, whitelisted index type, parameters, vectors, IDs, metadata and algorithm state. JSON is written to a sibling temporary file, fsynced and atomically replaced. HNSW restores graph links and generator state; KD-tree rebuilds its bounds; IVF restores centroids and rebuilds list assignments. Unsupported versions and mismatched index types fail visibly.

No old-format migration, transaction log, concurrent writer protocol, compression or distributed storage is provided.


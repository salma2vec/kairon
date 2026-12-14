"""Cross-algorithm contracts and independent exact-oracle regressions."""
import json
import numpy as np
import pytest
from kairon import HNSWIndex, KDIndex, IVFIndex, DistanceMetric


def oracle(points, ids, query, k, metric="l2"):
    points = np.asarray(points, dtype=float)
    query = np.asarray(query, dtype=float)
    if metric == "l2":
        distances = np.sum((points - query) ** 2, axis=1)
    else:
        denom = np.linalg.norm(points, axis=1) * np.linalg.norm(query)
        similarity = np.divide(points @ query, denom, out=np.zeros(len(points)), where=denom > 0)
        distances = 1 - np.clip(similarity, -1, 1)
    return sorted(zip(ids, distances), key=lambda row: (row[1], row[0]))[:k]


@pytest.mark.parametrize("strategy", ["median", "variance"])
@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_kd_independent_queries_match_exact_oracle(strategy, metric):
    rng = np.random.default_rng(911)
    points, queries = rng.normal(size=(173, 7)), rng.normal(size=(19, 7))
    ids = (np.arange(len(points)) * 13 - 100).tolist()
    index = KDIndex.build(points, ids=ids, leaf_size=6, split_strategy=strategy, distance=metric)
    assert index.root.left is not None
    for query in queries:
        actual, expected = index.search(query, 11), oracle(points, ids, query, 11, metric)
        assert [i for i, _ in actual] == [i for i, _ in expected]
        np.testing.assert_allclose([d for _, d in actual], [d for _, d in expected], atol=1e-12)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_ivf_full_probe_exact_and_partial_probe_is_real(metric):
    rng = np.random.default_rng(34)
    centers = rng.normal(size=(6, 8)) * 10
    points = np.concatenate([c + rng.normal(scale=.08, size=(30, 8)) for c in centers])
    ids = (np.arange(len(points)) * 9 + 41).tolist()
    index = IVFIndex.build(points, ids=ids, nlist=6, nprobe=1, distance=metric)
    for query in centers + rng.normal(scale=.1, size=centers.shape):
        actual = index.search(query, k=12, nprobe=index.nlist)
        expected = oracle(points, ids, query, 12, metric)
        assert [i for i, _ in actual] == [i for i, _ in expected]
        np.testing.assert_allclose([d for _, d in actual], [d for _, d in expected], atol=1e-12)
    partial = index.search(centers[0], k=len(points), nprobe=1)
    assert 0 < len(partial) < len(points)


@pytest.mark.parametrize("metric", ["l2", "cosine"])
def test_hnsw_independent_queries_recall(metric):
    rng = np.random.default_rng(830)
    points, queries = rng.normal(size=(350, 20)), rng.normal(size=(24, 20))
    ids = (np.arange(len(points)) * 11 + 500).tolist()
    index = HNSWIndex.build(points, ids=ids, distance=metric, M=12, ef_construct=100, seed=830)
    recalls = []
    for query in queries:
        expected = {i for i, _ in oracle(points, ids, query, 10, metric)}
        actual = {i for i, _ in index.search(query, k=10, ef_search=100)}
        recalls.append(len(expected & actual) / 10)
    assert np.mean(recalls) >= .90
    assert len(index.layers) >= 2
    assert any(index.layers[0].values())


@pytest.mark.parametrize("kind", [HNSWIndex, KDIndex, IVFIndex])
def test_external_ids_deletion_filtering_and_reopen(kind, tmp_path):
    points = np.array([[0., 0.], [1., 2.], [4., 1.], [7., 3.]])
    ids = [-7, 40, 900, 1031]
    index = kind.build(points, ids=ids)
    index.add_metadata([{"group": "x"}, {"group": "y"}, {"group": "x"}, {"group": "y"}])
    index.metadata_store.enable_indexing("group")
    assert index.delete(40) == 1
    assert index.delete([40, 999999]) == 0
    assert set(index.vectors) == {-7, 900, 1031}
    assert index.metadata_store.get(40) is None
    index.add([[2., 3.]])  # auto IDs continue beyond the maximum external ID
    assert 1032 in index.vectors
    index.add_metadata([{"group": "x", "score": .8}], ids=[1032])
    assert {i for i, _ in index.search([0., 0.], 100, filters={"group": {"eq": "x"}})} == {-7, 900, 1032}
    path = tmp_path / "checkpoint.json"
    index.save(path)
    loaded = kind.load(path)
    assert loaded.ntotal == 4
    assert loaded.search([0., 0.], 4, filters={}) == index.search([0., 0.], 4, filters={})
    assert loaded.search([0., 0.], 4, hybrid_weight=.5) == index.search([0., 0.], 4, hybrid_weight=.5)
    assert loaded.delete(list(loaded.vectors)) == 4
    assert loaded.search([0., 0.], 10) == []
    loaded.save(path)
    assert kind.load(path).ntotal == 0


@pytest.mark.parametrize("kind", [HNSWIndex, KDIndex, IVFIndex])
def test_atomic_input_validation_and_copy_isolation(kind):
    points = np.array([[0., 1.], [2., 3.]])
    index = kind.build(points, ids=[10, 20])
    points[0] = 100
    assert np.array_equal(index.vectors[10], [0., 1.])
    for values, ids in [([[1., 1.], [2., 2.]], [30, 30]),
                        ([[1., 1.], [2., 2.]], [30, 10]),
                        ([[1., 1.], [float("nan"), 0]], [30, 40])]:
        with pytest.raises(ValueError):
            index.add(values, ids=ids)
        assert index.ntotal == 2
    with pytest.raises(ValueError):
        index.search([float("inf"), 0])
    with pytest.raises(ValueError):
        index.search([0., 0.], -1)


def test_metadata_updates_remove_stale_index_entries_and_validate_predicates():
    index = KDIndex.build([[0., 0.], [1., 0.]], ids=[41, 52])
    index.add_metadata([{"group": "old", "value": 4}, {"group": "old", "value": "text"}])
    index.metadata_store.enable_indexing("group")
    index.add_metadata([{"group": "new", "value": 8}], ids=[41])
    assert {i for i, _ in index.search([0., 0.], filters={"group": {"eq": "old"}})} == {52}
    assert index.search([0., 0.], filters={"value": {"gte": 3, "lt": 8}}) == []
    assert index.search([0., 0.], filters={"group": {"eq": "new", "ne": "new"}}) == []
    with pytest.raises(ValueError):
        index.search([0., 0.], filters={"value": {"typo": 4}})


@pytest.mark.parametrize("kind", [HNSWIndex, KDIndex, IVFIndex])
def test_identical_zero_and_empty_vectors(kind, tmp_path):
    index = kind.build(np.zeros((8, 3)), distance=DistanceMetric.COSINE)
    assert len(index.search(np.zeros(3), k=4)) == 4
    assert all(d == 1.0 for _, d in index.search(np.zeros(3), k=4))
    empty = kind.build(np.empty((0, 3)))
    path = tmp_path / "empty.json"
    empty.save(path)
    restored = kind.load(path)
    restored.add([[1., 2., 3.]], ids=[812])
    assert restored.search([1., 2., 3.], 1)[0][0] == 812


def test_hnsw_reload_retains_rng_for_next_insert(tmp_path):
    rng = np.random.default_rng(79)
    index = HNSWIndex.build(rng.normal(size=(40, 6)), M=6, ef_construct=30)
    path = tmp_path / "graph.json"
    index.save(path)
    restored = HNSWIndex.load(path)
    more = rng.normal(size=(12, 6))
    index.add(more)
    restored.add(more)
    assert restored.layers == index.layers
    assert restored.node_levels == index.node_levels


def test_corrupt_or_wrong_type_checkpoints_rejected(tmp_path):
    path = tmp_path / "bad.json"
    index = KDIndex.build([[1., 2.]])
    index.save(path)
    with pytest.raises(ValueError):
        HNSWIndex.load(path)
    data = json.loads(path.read_text())
    data["version"] = 999
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        KDIndex.load(path)

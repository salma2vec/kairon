"""
Test metadata store and filtering functionality.
"""

from kairon.metadata import MetadataStore, FilterEvaluator, hybrid_score


def test_metadata_add_get():
    """Test basic metadata add and retrieval."""
    store = MetadataStore()
    store.add(1, {"severity": "P1", "service": "auth", "timestamp": 1680000000})
    store.add(2, {"severity": "P2", "service": "api"})

    assert store.get(1) == {"severity": "P1", "service": "auth", "timestamp": 1680000000}
    assert store.get(2) == {"severity": "P2", "service": "api"}
    assert store.get(999) is None


def test_metadata_exact_filter():
    """Test exact match filtering."""
    store = MetadataStore()
    store.add(1, {"severity": "P1", "service": "auth"})
    store.add(2, {"severity": "P2", "service": "auth"})
    store.add(3, {"severity": "P1", "service": "api"})

    # Single field filter
    filter_expr = {"severity": {"eq": "P1"}}
    result = store.filter_ids(filter_expr)
    assert result == {1, 3}

    # Multiple field AND
    filter_expr = {"severity": {"eq": "P1"}, "service": {"eq": "auth"}}
    result = store.filter_ids(filter_expr)
    assert result == {1}


def test_metadata_range_filter():
    """Test range filtering for numeric fields."""
    store = MetadataStore()
    store.add(1, {"timestamp": 1680000000, "count": 100})
    store.add(2, {"timestamp": 1680001000, "count": 200})
    store.add(3, {"timestamp": 1680002000, "count": 50})

    # Greater than
    filter_expr = {"timestamp": {"gte": 1680001000}}
    result = store.filter_ids(filter_expr)
    assert result == {2, 3}

    # Range
    filter_expr = {"timestamp": {"gte": 1680000500, "lte": 1680001500}}
    result = store.filter_ids(filter_expr)
    assert result == {2}


def test_metadata_boolean_ops():
    """Test boolean composition (AND, OR, NOT)."""
    store = MetadataStore()
    store.add(1, {"severity": "P1", "service": "auth"})
    store.add(2, {"severity": "P2", "service": "auth"})
    store.add(3, {"severity": "P1", "service": "api"})

    # OR
    filter_expr = {"or": [{"severity": {"eq": "P1"}}, {"service": {"eq": "api"}}]}
    result = store.filter_ids(filter_expr)
    assert result == {1, 3}

    # AND
    filter_expr = {"and": [{"severity": {"eq": "P1"}}, {"service": {"eq": "auth"}}]}
    result = store.filter_ids(filter_expr)
    assert result == {1}

    # NOT
    filter_expr = {"not": {"severity": {"eq": "P1"}}}
    result = store.filter_ids(filter_expr)
    assert result == {2}


def test_metadata_inverted_index():
    """Test inverted index optimization for exact matches."""
    store = MetadataStore()
    store.enable_indexing("severity")
    
    store.add(1, {"severity": "P1", "service": "auth"})
    store.add(2, {"severity": "P2", "service": "auth"})
    store.add(3, {"severity": "P1", "service": "api"})

    # This should use inverted index
    filter_expr = {"severity": {"eq": "P1"}}
    result = store.filter_ids(filter_expr)
    assert result == {1, 3}


def test_metadata_candidate_filtering():
    """Test filtering with candidate ID set (for hybrid search)."""
    store = MetadataStore()
    store.add(1, {"severity": "P1"})
    store.add(2, {"severity": "P2"})
    store.add(3, {"severity": "P1"})

    # Filter only within candidates
    candidates = {1, 2}
    filter_expr = {"severity": {"eq": "P1"}}
    result = store.filter_ids(filter_expr, candidate_ids=candidates)
    assert result == {1}  # Only 1 is in candidates and matches


def test_hybrid_score():
    """Test hybrid scoring function."""
    # Test basic combination (with normalization)
    # vector_dist=0.5 -> normalized to 0.5/100 = 0.005 (capped at 1.0)
    # metadata_score=0.3 -> normalized to 0.3
    score = hybrid_score(vector_dist=0.5, metadata_score=0.3, vector_weight=0.7)
    vector_norm = min(0.5 / 100.0, 1.0)
    expected = 0.7 * vector_norm + 0.3 * 0.3
    assert abs(score - expected) < 1e-5  # Relax tolerance

    # Test weight extremes (account for normalization)
    score_all_vector = hybrid_score(0.5, 0.3, vector_weight=1.0)
    vector_norm = min(0.5 / 100.0, 1.0)  # Vector gets normalized
    assert abs(score_all_vector - vector_norm) < 1e-5

    score_all_metadata = hybrid_score(0.5, 0.3, vector_weight=0.0)
    assert abs(score_all_metadata - 0.3) < 1e-5


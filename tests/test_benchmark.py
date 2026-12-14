import json
import pytest
from kairon.benchmark import run_suite


def test_seeded_lifecycle_oracle_panel(tmp_path):
    output = tmp_path / 'panel'
    result = run_suite(output, seed=71, size=100)
    assert result['rows'] == 576
    assert result['exact_oracle_mismatches'] == result['budget_violations'] == 0
    protocol = json.loads((output / 'protocol.json').read_text())
    assert protocol['fingerprints']['delete'] == protocol['fingerprints']['reopen']
    assert set(protocol['fingerprints']) == {'initial', 'upsert', 'delete', 'reopen'}
    assert result['heldout_policy']['queries'] == 8
    with pytest.raises(ValueError, match='new or empty'):
        run_suite(output)

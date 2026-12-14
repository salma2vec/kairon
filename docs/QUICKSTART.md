# Quick start

Install with `python -m pip install -e . pytest`, then run `python -m pytest -q` and `python examples/basic_demo.py`.

```python
import numpy as np
from kairon import KDIndex, IVFIndex

points = np.array([[0., 0.], [1., 0.], [3., 2.]])
ids = [41, 800, -5]
exact = KDIndex.build(points, ids=ids, leaf_size=1)
approx = IVFIndex.build(points, ids=ids, nlist=2, nprobe=1, seed=42)

print(exact.search([1., 0.], k=2))
print(approx.search([1., 0.], k=2, nprobe=2))  # full probing is exact

exact.add_metadata([{"group": "a"}, {"group": "b"}, {"group": "a"}])
print(exact.search([1., 0.], filters={"group": {"eq": "a"}}))

exact.delete(800)
exact.save("exact.json")
loaded = KDIndex.load("exact.json")
assert 800 not in loaded.vectors
```

All indices return external IDs and distances. L2 distances are squared. Pass `distance="cosine"` for cosine distance. Filtered queries use exact ranking over the eligible set. See the README for hybrid-cost semantics and persistence limitations.




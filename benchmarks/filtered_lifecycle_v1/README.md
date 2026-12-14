# Filtered lifecycle panel

Reproduce with `python -m kairon benchmark --output benchmarks/new-run`.
The retained seed is 20261215: 160 vectors in six dimensions; 12 query cases
cover four selectivities and aligned/opposed/independent query locations.
Four lifecycle phases, four strategies and three distance budgets produce
576 rows. Every exact report is checked against an independent squared-L2
oracle with deterministic external-ID ties. No exact-report disagreement or
budget violation occurred. Runtime columns are observations from one CPU run.

At 64 distance evaluations, mean recall@5 is 0.771 for graph traversal, 0.779
for two-hop traversal and 0.946 for IVF (48 cases per strategy). Minima are 0,
0 and 0.6 respectively. These small synthetic results are not a comparative
production benchmark. Sparse eligible scans can be cheaper than graph search;
the dispatcher exposes that choice.

A graph policy selected on eight calibration queries uses 64 distances. On
eight distinct held-out queries its mean recall is 0.975; one query achieves
0.8, below the 0.9 calibration target. This is why the policy records empirical
evidence and does not promise future-query recall. Source hashes, corpus and
query generation, update phases and content fingerprints are in protocol.json.

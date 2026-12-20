"""One-shot spatial out-of-sample test of release candidate v1.2-a on KXHIGHPHIL / KPHL and KXHIGHLAX / KLAX.

Specification: ``configs/spatial_oos_phl_lax_frozen.json`` (frozen before any Philadelphia or Los Angeles row was
ingested). ``unlock`` is the guard-unlock scope; the other modules are plumbing that run the frozen candidate
unchanged on the two new stations.
"""

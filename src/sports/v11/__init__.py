"""Challenger v1.1: mid-bracket and city-agnostic upgrades, built and benchmarked on development dates only.

Every entry point goes through ``v11.guard`` first: climate dates <= 2026-08-20, no row available after
2026-08-21 04:00 UTC, only the five development stations (KNYC, KMDW, KMIA, KAUS, KDEN) and their
forecast offices, and no holdout artifact. Philadelphia and Los Angeles are refused by name.
"""

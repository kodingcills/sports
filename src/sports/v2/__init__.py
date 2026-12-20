"""Challenger v2: execution-first simplex-aware logit market maker (development only, paper only).

* ``simplex``       -- mutually exclusive n-bracket synthetic cost / payoff identities, no-arbitrage band
                       checks, Euclidean (Wang & Carreira-Perpinan 2013) and KL simplex projections and the
                       per-bracket passive cross-bracket mispricing signal.
* ``amm``           -- softmax-coordinate reservation prices with multinomial-Jacobian inventory skew,
                       variance-scaled half-spreads, post-only 1c grid quantisation, exposure caps and the
                       passive synthetic-side router.
* ``state_machine`` -- toxicity-timed quoting finite state machine (reserved cancel budget, idempotent client
                       order ids, conservative exposure accounting while cancels are in flight).
* ``schedule``      -- toxicity schedule (METAR, SPECI, synoptic 6-hour groups, DSM / CLI / TWC windows).
* ``guard``         -- development-date, dev-city, holdout-path and read-only guards.
* ``backtest`` / ``report`` -- the development backtest and ``reports/challenger-v2-dev.md``.

Nothing in this package places, amends or cancels a live order: the only order gateway is ``guard.PaperGateway``.
"""

#!/usr/bin/env python3
"""Track 2 live-latency verdict: stream-read the closed compact WS L2 tape for 2026-12-24 (plus the tail of
2026-12-23 so books are carried across ET midnight) and save compact per-ticker TOB arrays and trades to
gitignored data/spl78/. Never decompresses to disk. $0 BQ, zero Kalshi REST."""
import gzip, json, collections, pathlib, numpy as np
REPO = pathlib.Path('/Users/tofuinparis/Projects/sports')
OUT = REPO / 'data/spl78'
tob = collections.defaultdict(list); trades = collections.defaultdict(list)
stats = {}
for d in ['2026-12-23', '2026-12-24']:
    n = 0; bad = 0
    with gzip.open(REPO / f'data/ws_l2_tape/{d}/l2_tob_and_trades.jsonl.gz', 'rt') as f:
        for line in f:
            o = json.loads(line); n += 1
            tk = o['market_ticker']
            if not o.get('book_valid', True): bad += 1
            t = o['recv_ts_ns'] / 1e9
            bid = o['best_yes_bid']; ask = o['best_yes_ask']
            tob[tk].append((t, np.nan if bid is None else bid, np.nan if ask is None else ask,
                            o['best_yes_bid_qty'] or 0.0, o['best_yes_ask_qty'] or 0.0, 1 if o.get('book_valid', True) else 0))
            if o['event_type'] == 'trade':
                trades[tk].append((t, o['trade_price_yes'], o['count'], 1 if o['taker_side'] == 'yes' else 0))
    stats[d] = {'lines': n, 'book_invalid': bad}
arr = {}
for tk, rows in tob.items():
    a = np.array(rows, dtype=np.float64)
    a = a[np.argsort(a[:, 0], kind='stable')]
    arr[tk + '|tob'] = a
for tk, rows in trades.items():
    a = np.array(rows, dtype=np.float64)
    a = a[np.argsort(a[:, 0], kind='stable')]
    arr[tk + '|trades'] = a
np.savez_compressed(OUT / 'tape_tob_trades_dec24.npz', **arr)
json.dump(stats, open(OUT / 'tape_extract_dec24_stats.json', 'w'), indent=1)
print(stats, len(tob), len(trades))

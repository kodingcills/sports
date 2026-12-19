"""Markdown report for the Milestone-3 frozen-holdout evaluation (every number from the results JSON)."""

from __future__ import annotations

from .arena3 import M3_ALL, M3_LABEL

LAB = {**M3_LABEL, "hurdle_bqn_raw": "Hurdle-BQN before ACI (diagnostic)"}
VAR_LABEL = {"fixed_25m": "fixed-clock, HFMETAR 25 min", "event_25m": "event-driven, HFMETAR 25 min",
             "fixed_15m": "fixed-clock, HFMETAR 15 min", "event_15m": "event-driven, HFMETAR 15 min"}
BAR1_MODELS = list(M3_ALL) + ["hurdle_bqn_raw"]
TRADE_MODELS = [m for m in M3_ALL if m != "market"]


def _f(x, nd=4, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _money(s):
    if s is None:
        return "—"
    v = float(s)
    return f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"


def _ci(ci, nd=4, money=False):
    if not ci:
        return "—"
    if money:
        return f"[{ci[0]:+,.2f}, {ci[1]:+,.2f}]"
    return f"[{ci[0]:+.{nd}f}, {ci[1]:+.{nd}f}]"


def _verdict(ci):
    if not ci:
        return ""
    return "better" if ci[1] < 0 else ("worse" if ci[0] > 0 else "n.s.")


def _diff(b1, m, k):
    if m == "market":
        return None
    return b1["bootstrap"]["diffs"].get(f"{m}-market", {}).get(k)


def _bar1_table(b1, models=BAR1_MODELS) -> list[str]:
    ov = b1["overall"]
    L = ["| Model | Brier | Log-loss | CRPS | ECE | Δ Brier [95% CI] | Δ Log-loss [95% CI] | Δ CRPS [95% CI] |",
         "|---|---|---|---|---|---|---|---|"]
    for m in models:
        if m not in ov:
            continue
        r = ov[m]
        cells = []
        for k in ("brier", "log_loss", "crps"):
            d = _diff(b1, m, k)
            cells.append("—" if d is None else f"{d['diff']:+.4f} {_ci(d['ci95'])} {_verdict(d['ci95'])}")
        L.append(f"| {LAB[m]} | {r['brier']:.4f} | {r['log_loss']:.4f} | {r['crps']:.4f} | {r['ece_debiased']:.4f} | "
                 + " | ".join(cells) + " |")
    return L


def _by(b1, key, metric="log_loss", models=BAR1_MODELS) -> list[str]:
    br = b1[key]
    L = ["| " + ("Hour" if key == "by_local_hour" else "Station") + " | n | " + " | ".join(LAB[m] for m in models) + " |",
         "|---" * (len(models) + 2) + "|"]
    for k, s in br.items():
        cells = []
        for m in models:
            v = s[m][metric]
            if m == "market":
                cells.append(f"{v:.4f}")
            else:
                d = s.get(f"{m}-market", {}).get(metric)
                cells.append(f"{v:.4f} ({d['diff']:+.4f} {_ci(d['ci95'])})" if d else f"{v:.4f}")
        lab = f"{int(k):02d}:00" if key == "by_local_hour" else k
        L.append(f"| {lab} | {s['n_event_snapshots']} | " + " | ".join(cells) + " |")
    return L


def _pnl_row(label, s, extra=""):
    return (f"| {label} | {s['n_trades']:,} | {s.get('contracts', s['n_trades']):,} | "
            f"{_f(s['win_rate'], 3) if s['win_rate'] is not None else '—'} | {_money(s['cost'])} | {_money(s['fees'])} | "
            f"{_money(s['net_pnl'])} | {_f(s['roi'], 3) if s['roi'] is not None else '—'} | "
            f"{_ci(s['net_ci95'], money=True)}{extra} |")


PNL_HDR = ["| Strategy | Trades | Contracts | Win rate | Cost | Fees (whole cent) | Net | ROI | Net 95% CI |",
           "|---|---|---|---|---|---|---|---|---|"]


def _dsr_lookup(out):
    return {(r["variant"], r["model"], r["strategy"]): r for r in out["dsr"]["rows"]}


def _summary(out) -> list[str]:
    res, fr = out["results"], out["frozen"]
    L = []
    for key in ("fixed_25m", "event_25m", "fixed_15m", "event_15m"):
        b1 = res[key]["bar1"]
        better = [LAB[m] for m in TRADE_MODELS if (_diff(b1, m, "log_loss") or {}).get("ci95", [0, 0])[1] < 0]
        worse = [LAB[m] for m in TRADE_MODELS if (_diff(b1, m, "log_loss") or {}).get("ci95", [0, 0])[0] > 0]
        L.append(f"- Bar 1 log-loss, {VAR_LABEL[key]}: significantly better than the market: "
                 f"{', '.join(better) or 'none'}; significantly worse: {', '.join(worse) or 'none'}.")
    dl = _dsr_lookup(out)
    for key in ("fixed_25m", "event_25m"):
        pos = []
        for m in TRADE_MODELS:
            th = fr["flat_theta"][key][m]
            s = res[key]["bar2"]["models"][m]["flat"][f"{th:.2f}"]
            if s["net_ci95"] and s["net_ci95"][0] > 0:
                pos.append(f"{LAB[m]} @ {th:.2f}")
        L.append(f"- Bar 2 flat 1-contract at the development-selected edge, {VAR_LABEL[key]}: net-P&L 95% CI above 0 "
                 f"for: {', '.join(pos) or 'none'}.")
        kpos = [LAB[m] for m in TRADE_MODELS
                if (res[key]["bar2"]["models"][m].get("kelly") or {}).get("net_ci95") and
                res[key]["bar2"]["models"][m]["kelly"]["net_ci95"][0] > 0]
        L.append(f"- Bar 2 depth-capped multinomial Kelly, {VAR_LABEL[key]}: net-P&L 95% CI above 0 for: "
                 f"{', '.join(kpos) or 'none'}.")
    p = fr["primary"]
    pk = f"{p['spine']}_{p['lag']}"
    th = fr["flat_theta"][pk][p["model"]]
    r = dl.get((pk, p["model"], f"flat@{th:.2f}"))
    if r:
        L.append(f"- Pre-registered primary ({LAB[p['model']]}, {VAR_LABEL[pk]}, flat at θ = {th:.2f}): net "
                 f"{_money(r['net_pnl'])} over {r['n_trades']:,} trades; daily Sharpe {r['sharpe_daily']:+.3f}, "
                 f"PSR(0) {_f(r['psr_vs_0'], 3)}, deflated Sharpe ratio {_f(r['dsr'], 3)} (cross-trial variance) / "
                 f"{_f(r.get('dsr_null_var'), 3)} (null sampling variance), N = {out['dsr']['n_trials']:,} trials.")
    n_dsr = sum(1 for x in out["dsr"]["rows"] if x["dsr"] is not None and x["dsr"] >= 0.95)
    n_dsr0 = sum(1 for x in out["dsr"]["rows"] if x.get("dsr_null_var") is not None and x["dsr_null_var"] >= 0.95)
    n_psr = sum(1 for x in out["dsr"]["rows"] if x["psr_vs_0"] is not None and x["psr_vs_0"] >= 0.95)
    L.append(f"- Of {len(out['dsr']['rows'])} holdout strategy rows: PSR(0) >= 0.95 for {n_psr}; deflated Sharpe ratio "
             f">= 0.95 for {n_dsr} (cross-trial variance) and {n_dsr0} (null sampling variance), "
             f"N = {out['dsr']['n_trials']:,} trials.")
    return L


def render(out: dict) -> str:
    fr, res, ds, g = out["frozen"], out["results"], out["dataset"], out["gates"]
    allp = all(v.get("passed") for v in g.values())
    L = ["# Milestone 3: alpha upgrades, frozen-holdout verification and live shadow daemon", "",
         f"Code `{out['git_sha']}` · dataset sha256 `{out['dataset_sha256'][:16]}…` · run id "
         f"`{(out.get('run_id') or '—')[:16]}…` · all gates passed: **{allp}** · generated by "
         f"`python -m sports.m3 holdout` in {out['seconds']:,.0f} s.", "",
         f"**Frozen holdout `{out['holdout']['start']}` .. `{out['holdout']['end']}` ({out['holdout']['days']} climate "
         f"dates, 5 cities), scored exactly once** (ledger `data/holdout_ledger.json`). Every model, feature, "
         f"hyperparameter, ensemble weight and trading threshold was fixed on climate dates <= {fr['dev_end']} "
         f"(`configs/m3_frozen.json`, development results sha256 `{fr['dev_results_sha256'][:16]}…`).", "",
         "## Summary (computed from the tables below)", ""]
    L += _summary(out)
    L += ["", "## Protocol", "",
          f"- Development / validation: climate dates <= {fr['dev_end']}. The development runner opens only an "
          "in-memory store with every point-in-time row available after 2026-08-21 04:00 UTC and every market, "
          "candle, label and snapshot of a later climate date deleted (`holdout.make_dev_store`, re-checked by "
          "`assert_dev_store`).",
          f"- Selected on development only: each model's flat edge threshold per variant (best development net P&L "
          f"with >= 30 trades); the hybrid stack's weights (frozen at the first holdout block: fit on out-of-fold "
          f"development predictions, never refit). Pre-registered, never tuned: every model hyperparameter, the "
          f"Kelly settings {fr['kelly']}, the ACI settings (alpha 0.2, gamma 0.05), the primary strategy {fr['primary']}.",
          "- Walk-forward inside the holdout: base models are refit weekly on labels known at each block start "
          "(the production protocol; hyperparameters frozen) and the ACI temperature keeps its pre-registered online "
          "update; neither selects anything.",
          f"- Weekly blocks from {out['folds']['base_start']} (warm-up {fr['folds']['warmup_days']} days, chosen so a "
          f"block starts exactly on {out['holdout']['start']}); 1-day embargo; labels = first non-preliminary CLI.",
          "- Fixed-clock snapshots: 06:00, 10:00, 14:00, 17:00 local. Event-driven snapshots: for each anchor, "
          "2 minutes after the first information arrival (hourly METAR / SPECI print, HRRR / NBM / LAMP drop) after "
          "the anchor, within 60 minutes; quotes from the latest 1-minute candle (60-minute candle on ties).", ""]
    # data
    L += ["## Data", "", "| Item | Count |", "|---|---|"]
    for k in ("kalshi_markets", "kalshi_candles_60m", "kalshi_candles_1m", "asos_observations", "cli_reports",
              "dsm_reports", "settlement_labels", "decision_snapshots"):
        L.append(f"| {k} | {ds[k]:,} |")
    for k, v in ds["nwp_rows_by_source"].items():
        L.append(f"| nwp_point_forecasts {k} | {v:,} |")
    L.append(f"| AIGFS first cycle in store | {ds['aigfs_first_init']} |")
    mi = out.get("m3_ingest") or {}
    if mi.get("event_spine"):
        es = mi["event_spine"]
        L.append(f"| event-driven anchors with a trigger | {es['with_trigger']:,} / {es['anchors']:,} "
                 f"(median delay {es['median_delay_min']} min; sources {es['trigger_sources']}) |")
    L += ["", "Publish / availability lags (`available_at_ts = init_ts + lag`; observations `obs_ts + lag`):", "",
          "| Source | Lag (s) | Basis |", "|---|---|---|"]
    basis = {"LAMP": "probe 4: NOMADS write time p99 + 10 min", "NBS": "probe 4: S3 LastModified, observed max",
             "NBE": "probe 4: S3 LastModified p99 + 10 min", "GFS_MOS": "conservative bound (unmeasured)",
             "AIGFS": "probe 2: S3 LastModified p99 + 10 min", "HRRR": "probe 2", "NBM_CORE": "probe 2", "GEFS": "probe 2"}
    for s in ("HRRR", "NBM_CORE", "GEFS", "LAMP", "NBS", "NBE", "GFS_MOS", "AIGFS"):
        L.append(f"| {s} | {out['nwp_publish_lag_s'][s]:,} | {basis[s]} |")
    L.append(f"| METAR/SPECI, HFMETAR (primary) | {out['obs_lags_s']['25m']} | above the 23.8-min worst IEM latency |")
    L.append(f"| HFMETAR (sensitivity) | {out['obs_lags_s']['15m']} | Milestone-2 near-live value |")
    # gates
    g1 = g["G1_leakage"]
    L += ["", "## Gates", "", "| Gate | Result | Detail |", "|---|---|---|"]
    if g1.get("passed"):
        L.append(f"| G1 leakage (real M3 store) | pass | cutoff {g1['cutoff']}; {g1['trials']} trials (randomise / delete / "
                 f"randomise) of every row available after the cutoff: {g1['future_rows']}; future NWP rows by source "
                 f"{g1['future_nwp_rows_by_source']}; future 1-min candles {g1['future_1min_candles']:,}; bit-identical: "
                 f"fixed + event-driven feature store ({g1['rows']}, {g1['n_columns']} columns) and predictions "
                 f"{g1['predictions_compared']} over {g1['blocks']} walk-forward blocks |")
    else:
        L.append(f"| G1 leakage | FAIL | {g1.get('error')} |")
    g2 = g["G2_oracle"]
    L.append(f"| G2 oracle | {'pass' if g2['passed'] else 'FAIL'} | pre-settlement CLI match {g2['pre_settlement']}, "
             f"first-final {g2['first_final']}, exceptions {g2['exceptions_recorded']}/{g2['exceptions_expected']} |")
    g3 = g["G3_invariants"]
    L.append(f"| G3 invariants | {'pass' if g3['passed'] else 'FAIL'} | {g3.get('summary', '')} |")
    L.append(f"| G4 provenance | {'pass' if g['G4_provenance']['passed'] else 'FAIL'} | clean working tree: "
             f"{not g['G4_provenance']['dirty_worktree']} |")
    # Bar 1
    for key in ("fixed_25m", "event_25m", "fixed_15m", "event_15m"):
        b1, cov = res[key]["bar1"], out["variants"][key]["coverage"]
        L += ["", f"## Holdout Bar 1 — {VAR_LABEL[key]}", "",
              f"{b1['overall']['n_event_snapshots']:,} event snapshots, {b1['overall']['n_market_snapshots']:,} market "
              f"snapshots, {b1['overall']['n_dates']} climate dates (coverage: {cov}). Δ = model − market, 95% CI from a "
              f"date-clustered bootstrap (B = {b1['bootstrap']['B']:,}).", ""]
        L += _bar1_table(b1)
        if key in ("fixed_25m", "event_25m"):
            L += ["", "By local decision hour, log-loss (Δ vs market [95% CI]):", ""] + _by(b1, "by_local_hour")
            L += ["", "By station, log-loss (Δ vs market [95% CI]):", ""] + _by(b1, "by_station")
    # Bar 2
    dl = _dsr_lookup(out)
    L += ["", "## Holdout Bar 2 — net P&L after real spreads and whole-cent taker fees", "",
          "Taker fills at the snapshot's ask (YES) or 1 − bid (NO), held to settlement, quotes older than 180 min never "
          "traded. Flat: one contract per signal at the development-selected edge θ. Kelly: exact 6-bracket "
          f"multinomial log-wealth maximiser on Baker-McHale-shrunk probabilities ({fr['kelly']}). Historical candles "
          "carry no depth: Kelly sizes are capped at the depth cap per bracket and side and assume that much is "
          "available at the touch. DSR = deflated Sharpe ratio of the daily net P&L "
          f"(N = {out['dsr']['n_trials']:,} trials, Var[SR] = {out['dsr']['var_sr']:.4g}).", ""]
    for key in ("fixed_25m", "event_25m", "fixed_15m", "event_15m"):
        L += [f"### {VAR_LABEL[key]}", "", PNL_HDR[0] + " Daily Sharpe | DSR | DSR (null var) |",
              PNL_HDR[1] + "---|---|---|"]
        for m in TRADE_MODELS:
            r = res[key]["bar2"]["models"][m]
            th = fr["flat_theta"][key][m]
            s = r["flat"][f"{th:.2f}"]
            d = dl[(key, m, f"flat@{th:.2f}")]
            L.append(_pnl_row(f"{LAB[m]} flat θ={th:.2f}", s) + f" {d['sharpe_daily']:+.3f} | {_f(d['dsr'], 3)} | "
                     f"{_f(d.get('dsr_null_var'), 3)} |")
            if "kelly" in r:
                d = dl[(key, m, "kelly")]
                L.append(_pnl_row(f"{LAB[m]} Kelly", r["kelly"]) + f" {d['sharpe_daily']:+.3f} | {_f(d['dsr'], 3)} | "
                         f"{_f(d.get('dsr_null_var'), 3)} |")
        L.append("")
    # lag sensitivity
    L += ["## HFMETAR lag sensitivity (25 min primary vs 15 min)", "",
          "| Model | Snapshots | Δ log-loss 25m [95% CI] | Δ log-loss 15m [95% CI] | Flat net 25m | Flat net 15m | "
          "Kelly net 25m | Kelly net 15m |", "|---|---|---|---|---|---|---|---|"]
    for spine in ("fixed", "event"):
        for m in TRADE_MODELS:
            a, b = res[f"{spine}_25m"], res[f"{spine}_15m"]
            da, db = _diff(a["bar1"], m, "log_loss"), _diff(b["bar1"], m, "log_loss")
            fa = a["bar2"]["models"][m]["flat"][f"{fr['flat_theta'][f'{spine}_25m'][m]:.2f}"]
            fb = b["bar2"]["models"][m]["flat"][f"{fr['flat_theta'][f'{spine}_15m'][m]:.2f}"]
            ka, kb = a["bar2"]["models"][m].get("kelly"), b["bar2"]["models"][m].get("kelly")
            L.append(f"| {LAB[m]} | {spine} | {da['diff']:+.4f} {_ci(da['ci95'])} | {db['diff']:+.4f} {_ci(db['ci95'])} | "
                     f"{_money(fa['net_pnl'])} | {_money(fb['net_pnl'])} | {_money(ka['net_pnl']) if ka else '—'} | "
                     f"{_money(kb['net_pnl']) if kb else '—'} |")
    # fixed vs event
    L += ["", "## Fixed-clock vs event-driven (HFMETAR 25 min)", "",
          "Each scheme is scored against the market quote of its own snapshot time.", "",
          "| Model | Market log-loss fixed | Market log-loss event | Δ log-loss fixed [CI] | Δ log-loss event [CI] | "
          "Δ Brier fixed [CI] | Δ Brier event [CI] | Flat net fixed | Flat net event | Kelly net fixed | Kelly net event |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    a, b = res["fixed_25m"], res["event_25m"]
    for m in TRADE_MODELS:
        dfl, del_ = _diff(a["bar1"], m, "log_loss"), _diff(b["bar1"], m, "log_loss")
        dfb, deb = _diff(a["bar1"], m, "brier"), _diff(b["bar1"], m, "brier")
        fa = a["bar2"]["models"][m]["flat"][f"{fr['flat_theta']['fixed_25m'][m]:.2f}"]
        fb = b["bar2"]["models"][m]["flat"][f"{fr['flat_theta']['event_25m'][m]:.2f}"]
        ka, kb = a["bar2"]["models"][m].get("kelly"), b["bar2"]["models"][m].get("kelly")
        L.append(f"| {LAB[m]} | {a['bar1']['overall']['market']['log_loss']:.4f} | "
                 f"{b['bar1']['overall']['market']['log_loss']:.4f} | {dfl['diff']:+.4f} {_ci(dfl['ci95'])} | "
                 f"{del_['diff']:+.4f} {_ci(del_['ci95'])} | {dfb['diff']:+.4f} {_ci(dfb['ci95'])} | "
                 f"{deb['diff']:+.4f} {_ci(deb['ci95'])} | {_money(fa['net_pnl'])} | {_money(fb['net_pnl'])} | "
                 f"{_money(ka['net_pnl']) if ka else '—'} | {_money(kb['net_pnl']) if kb else '—'} |")
    # theta sensitivity
    L += ["", "## Edge-threshold sensitivity on the holdout (flat 1 contract; not used for any selection)", "",
          "| Variant | Model | θ = 0.02 | θ = 0.05 | θ = 0.08 | θ = 0.10 |", "|---|---|---|---|---|---|"]
    for key in ("fixed_25m", "event_25m", "fixed_15m", "event_15m"):
        for m, r in res[key]["theta_sensitivity"]["models"].items():
            cells = [f"{r['flat'][t]['n_trades']:,} / {_money(r['flat'][t]['net_pnl'])} {_ci(r['flat'][t]['net_ci95'], money=True)}"
                     for t in ("0.02", "0.05", "0.08", "0.10")]
            L.append(f"| {VAR_LABEL[key]} | {LAB[m]} | " + " | ".join(cells) + " |")
    # DSR
    L += ["", "## Deflated Sharpe ratio (multiple-testing adjustment)", "",
          f"Trials N = {out['dsr']['n_trials']:,}: Milestone 1 {out['dsr']['prior_trials']['milestone_1']} + Milestone 2 "
          f"{out['dsr']['prior_trials']['milestone_2']:,} strategy configurations, {out['dsr']['dev_trials']} Milestone-3 "
          f"development configurations, {out['dsr']['holdout_rows']} holdout strategy rows and "
          f"{out['dsr']['holdout_sensitivity_rows']} holdout threshold-sensitivity rows. Var[SR] = variance of the "
          f"daily Sharpe ratios of the development trials ({out['dsr']['var_sr']:.4g}); it mixes sampling noise with "
          "real differences between strategies (EMOS+ vs the residual models), so the expected maximum SR0 is high. The "
          "second reading uses the null sampling variance of a daily Sharpe estimate over the holdout, 1 / (T − 1) "
          "(both readings fixed before the holdout run). N counts correlated configurations as independent, which is "
          "conservative.", "",
          "| Variant | Model | Strategy | Trades | Net | Daily SR | Skew | Kurtosis | PSR(0) | SR0 | DSR | SR0 (null var) | "
          "DSR (null var) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(out["dsr"]["rows"], key=lambda x: -(x["sharpe_daily"] if x["sharpe_daily"] is not None else -9)):
        L.append(f"| {r['variant']} | {LAB[r['model']]} | {r['strategy']} | {r['n_trades']:,} | {_money(r['net_pnl'])} | "
                 f"{r['sharpe_daily']:+.3f} | {_f(r['skew'], 2)} | {_f(r['kurtosis'], 2)} | {_f(r['psr_vs_0'], 3)} | "
                 f"{r['sr0_expected_max']:.3f} | {_f(r['dsr'], 3)} | {_f(r.get('sr0_null_var'), 3)} | "
                 f"{_f(r.get('dsr_null_var'), 3)} |")
    # development summary
    dev = out.get("dev")
    if dev:
        L += ["", "## Development / validation summary (climate dates <= " + fr["dev_end"] + ")", "",
              f"Development results file matches the frozen sha256: {out.get('dev_sha256_matches_frozen')}. "
              f"Scored window {dev['folds']['stack_start']} .. {dev['dev_end']}.", "",
              "| Variant | Model | Δ log-loss vs market [95% CI] | Δ Brier [95% CI] | Selected θ | Flat net at θ | Kelly net |",
              "|---|---|---|---|---|---|---|"]
        for key in ("fixed_25m", "event_25m", "fixed_15m", "event_15m"):
            v = dev["variants"][key]
            for m in TRADE_MODELS:
                d1, d2 = _diff(v["bar1"], m, "log_loss"), _diff(v["bar1"], m, "brier")
                th = dev["selection"][key][m]
                s = v["bar2"]["models"][m]["flat"][f"{th:.2f}"]
                k = v["bar2"]["models"][m].get("kelly")
                L.append(f"| {VAR_LABEL[key]} | {LAB[m]} | {d1['diff']:+.4f} {_ci(d1['ci95'])} | {d2['diff']:+.4f} "
                         f"{_ci(d2['ci95'])} | {th:.2f} | {_money(s['net_pnl'])} ({s['n_trades']:,} tr) | "
                         f"{_money(k['net_pnl']) if k else '—'} |")
            L.append(f"| {VAR_LABEL[key]} | {LAB['market']} | log-loss {v['bar1']['overall']['market']['log_loss']:.4f} "
                     f"({v['bar1']['overall']['n_event_snapshots']:,} event snapshots) | | | | |")
    # diagnostics
    L += ["", "## Walk-forward diagnostics (holdout run)", ""]
    for key in ("fixed_25m", "event_25m"):
        d = out["variants"][key]["diag"]
        frozen = [s for s in d["stack"] if s.get("frozen_here")]
        L.append(f"- {VAR_LABEL[key]}: {len(d['blocks'])} weekly blocks, wall clock {d['seconds']:,.0f} s; ACI "
                 f"temperature first {d['aci'][0]['tau']:.3f}, at the holdout start "
                 f"{next((a['tau'] for a in d['aci'] if a['block_start'] >= out['holdout']['start']), float('nan')):.3f}, "
                 f"last {d['aci'][-1]['tau']:.3f}.")
        if frozen:
            w = frozen[0]["weights"]
            L.append(f"  Frozen stack weights (fit on dates <= {frozen[0]['train_max_climate_date']}): "
                     + "; ".join(f"{h}:00 " + ", ".join(f"{k[2:]} {v:+.2f}" for k, v in ws.items()) for h, ws in w.items()))
    L += ["", "## Live shadow daemon and AIFS logger", "",
          "- `python -m sports.shadow` (hard read-only paper mode; no order-placement code exists): polls Kalshi "
          "public L2 order books (optional authenticated WebSocket with `KALSHI_API_KEY_ID` + `KALSHI_PRIVATE_KEY_PATH`, "
          "falling back to public REST), records IEM METAR/SPECI/HFMETAR rows with first-seen times (a live latency "
          "measurement), NBS runs, a free-data censored-normal model, depth-walking taker fills with exact whole-cent "
          "fees per level, and a passive maker that cancels every quote during :51-:56 and around NWP drops; all into "
          "`data/shadow.duckdb`. Not part of the historical scores above.",
          "- `python -m sports.ingest.aifs_daily`: logs ECMWF open-data AIFS 2 m temperature at the 5 stations with "
          "`available_at_ts` = first-seen time, for live capture going forward (the open archive keeps only a few "
          "days, so AIFS is not in the historical store).", ""]
    L += ["## Disclosures", "",
          "- The holdout dates were already part of the Milestone-1 (2026-10-20..12-18) and Milestone-2 "
          "(2025-05-14..2026-12-18) out-of-sample windows. Milestone 3 freezes them for its own development, but the "
          "Milestone-2 architecture this milestone builds on was chosen after those runs; the deflated Sharpe ratio "
          "counts the Milestone-1/2 trials for this reason.",
          "- GFS MOS publish lag is a conservative bound (6 h), not a measurement; LAMP's lag comes from 24 cycles of "
          "one day (NOMADS keeps about two days); NBS / NBE from 7 days of S3 LastModified (recent window only).",
          "- AIGFS is available from 2026-04-16 only and its 1,383-min availability lag makes the D−1 cycles the newest "
          "usable; earlier snapshots carry NaN AIGFS features with `has_aigfs = 0`. AIGEFS is not used (probe 2: "
          "re-copied objects, availability lag > 3 days). GraphCast-GFS (2024-02..2026-05, experimental) is not used.",
          "- The 1-minute candles omit minutes without a book change; the latest candle at or before as_of is taken as "
          "the book state. Volume / open-interest features use 60-minute candles for both snapshot kinds.",
          "- HFMETAR T-groups are whole °C (SPEC 4.6); they enter M_t as a lower bound in every variant.",
          "- Kelly and flat fills assume the displayed top of book is executable at the quoted size up to the depth "
          "cap; historical L2 depth is not available. The shadow daemon records real L2 depth going forward.", ""]
    return "\n".join(L) + "\n"

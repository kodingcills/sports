#!/usr/bin/env python3
"""ATP & WTA tennis: surface-Elo + fatigue model vs Pinnacle / Bet365, and single-book
Bet365 vs Pinnacle sharp-vs-soft test. Offline, $0. Reads only data/spl104/.

Run from the repo root:
    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/tennis_elo_odds_falsification.py

Writes data/spl104/results.json (gitignored). The markdown report is written by hand from it.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import csv
import datetime as dt
import json
import math
import re
import sys
import zipfile
from collections import defaultdict, Counter
from xml.etree import ElementTree as ET

import numpy as np
import lightgbm as lgb
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "spl104")
SEED = 20261227
N_BOOT = 2000
YEARS = list(range(2016, 2027))
OOS_YEARS = list(range(2021, 2027))

# ----------------------------------------------------------------------------- xlsx (stdlib)
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def _col_idx(ref):
    s = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in s:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx(path):
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        root = ET.fromstring(z.read("xl/sharedStrings.xml"))
        for si in root.findall(NS + "si"):
            ss.append("".join(t.text or "" for t in si.iter(NS + "t")))
    styles = ET.fromstring(z.read("xl/styles.xml"))
    numfmts = {}
    nf = styles.find(NS + "numFmts")
    if nf is not None:
        for f in nf.findall(NS + "numFmt"):
            numfmts[int(f.get("numFmtId"))] = f.get("formatCode")
    date_styles = set()
    for i, xf in enumerate(styles.find(NS + "cellXfs").findall(NS + "xf")):
        fid = int(xf.get("numFmtId", "0"))
        code = numfmts.get(fid, "").lower()
        code = re.sub(r'"[^"]*"|\[[^\]]*\]', "", code)
        if fid in (14, 15, 16, 17, 22) or (("d" in code or "y" in code) and "m" in code):
            date_styles.add(i)
    sheet = sorted(n for n in z.namelist() if n.startswith("xl/worksheets/sheet"))[0]
    rows = []
    for _, el in ET.iterparse(z.open(sheet)):
        if el.tag == NS + "row":
            row = {}
            for c in el.findall(NS + "c"):
                t, s = c.get("t"), c.get("s")
                v = c.find(NS + "v")
                if t == "s" and v is not None:
                    val = ss[int(v.text)]
                elif t == "inlineStr":
                    val = "".join(x.text or "" for x in c.iter(NS + "t"))
                elif v is not None:
                    val = v.text
                    if s is not None and int(s) in date_styles:
                        val = ("DATE", float(val))
                else:
                    val = None
                row[_col_idx(c.get("r"))] = val
            if row:
                rows.append([row.get(i) for i in range(max(row) + 1)])
            el.clear()
    hdr = [str(h).strip() if h is not None else "" for h in rows[0]]
    out = []
    for r in rows[1:]:
        r = r + [None] * (len(hdr) - len(r))
        out.append(dict(zip(hdr, r)))
    return out


def to_date(v):
    if isinstance(v, tuple):
        return dt.date(1899, 12, 30) + dt.timedelta(days=int(v[1]))
    if v is None:
        return None
    s = str(v)[:10]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            pass
    return None


def to_float(v):
    if v is None:
        return None
    try:
        f = float(str(v).strip())
    except ValueError:
        return None
    if not math.isfinite(f):
        return None
    return f


def to_odds(v):
    f = to_float(v)
    if f is None or f <= 1.0 or f > 100:
        return None
    return f


# ----------------------------------------------------------------------------- loading
def norm_comment(c):
    if c is None:
        return "Missing"
    c = str(c).strip()
    cl = c.lower()
    if cl in ("rrtired",):
        return "Retired"
    if cl in ("walkoer",):
        return "Walkover"
    return c


def tier_group(tour, tier):
    t = (tier or "").strip()
    if t == "Grand Slam":
        return "Grand Slam"
    if tour == "ATP":
        if t == "Masters 1000":
            return "Masters/1000"
        if t == "ATP500":
            return "500"
        if t == "ATP250":
            return "250"
        return "Finals"
    # WTA
    if t in ("WTA1000",):
        return "Masters/1000"
    if t in ("WTA500", "Premier"):
        return "500"
    if t == "International" or t.startswith("WTA25") or t.startswith("WTA26") or t.startswith("WTA27"):
        return "250"
    return "Finals"


def load_all():
    recs = []
    sources = {}
    for tour in ("ATP", "WTA"):
        for y in YEARS:
            p = os.path.join(DATA, f"{tour.lower()}_{y}.xlsx")
            if os.path.exists(p):
                rows = read_xlsx(p)
                sources[f"{tour}_{y}"] = os.path.basename(p) + " (tennis-data.co.uk via Internet Archive)"
            elif tour == "ATP" and y == 2018:
                rows = []
                with open(os.path.join(DATA, "ad_odds.csv"), encoding="latin-1") as fh:
                    for r in csv.DictReader(fh):
                        if r["Year"] == "2018":
                            rows.append(r)
                sources["ATP_2018"] = ("ad_odds.csv (GitHub mirror austindinhh/tennis-match-predictor of tennis-data.co.uk; "
                                       "archive copy of 2018.xlsx unavailable). Mirror verified identical to archived 2017 ATP file.")
            else:
                raise FileNotFoundError(p)
            for i, r in enumerate(rows):
                d = to_date(r.get("Date"))
                tier = r.get("Series") if tour == "ATP" else r.get("Tier")
                sets = []
                for k in range(1, 6):
                    a, b = to_float(r.get(f"W{k}")), to_float(r.get(f"L{k}"))
                    if a is None and b is None:
                        continue
                    sets.append((a, b))
                recs.append(dict(
                    tour=tour, season=y, date=d, tournament=(r.get("Tournament") or "").strip(),
                    tier=tier, tier_grp=tier_group(tour, tier), surface=(r.get("Surface") or "").strip(),
                    court=(r.get("Court") or "").strip(), rnd=(r.get("Round") or "").strip(),
                    best_of=to_float(r.get("Best of")) or 3,
                    winner=(r.get("Winner") or "").strip(), loser=(r.get("Loser") or "").strip(),
                    wrank=to_float(r.get("WRank")), lrank=to_float(r.get("LRank")),
                    wsets=to_float(r.get("Wsets")), lsets=to_float(r.get("Lsets")),
                    sets=sets, comment=norm_comment(r.get("Comment")),
                    psw=to_odds(r.get("PSW")), psl=to_odds(r.get("PSL")),
                    b365w=to_odds(r.get("B365W")), b365l=to_odds(r.get("B365L")),
                    src_order=i,
                ))
    # fix one corrupt WTA 2026 date (Iasi Open listed as 2029-07-20)
    for m in recs:
        if m["date"] and m["date"].year > 2026:
            same = [x["date"] for x in recs if x["tournament"] == m["tournament"] and x["season"] == m["season"]
                    and x["date"] and x["date"].year == m["season"]]
            m["date_fixed"] = True
            m["date"] = min(same) if same else dt.date(m["season"], 7, 20)
    return recs, sources


def completed_sets(sets):
    n = 0
    for a, b in sets:
        if a is None or b is None:
            continue
        hi, lo = max(a, b), min(a, b)
        if (hi >= 6 and hi - lo >= 2) or hi == 7:
            n += 1
    return n


# ----------------------------------------------------------------------------- features
SURFACES = ("Hard", "Clay", "Grass")


def k_factor(n):
    return 250.0 / ((n + 5.0) ** 0.4)


def build_features(recs):
    """Strictly causal: all features for matches on date D use only matches dated < D.
    Walkovers are dropped entirely (never played). Retirements count as played matches."""
    played = [m for m in recs if m["comment"] not in ("Walkover", "Cancelled", "Sched", "Missing") and m["date"]]
    played.sort(key=lambda m: (m["date"], m["tour"], m["tournament"], m["src_order"]))
    elo = {"ATP": defaultdict(lambda: 1500.0), "WTA": defaultdict(lambda: 1500.0)}
    elo_n = {"ATP": Counter(), "WTA": Counter()}
    selo = {"ATP": {s: defaultdict(lambda: 1500.0) for s in SURFACES},
            "WTA": {s: defaultdict(lambda: 1500.0) for s in SURFACES}}
    selo_n = {"ATP": {s: Counter() for s in SURFACES}, "WTA": {s: Counter() for s in SURFACES}}
    hist = {"ATP": defaultdict(list), "WTA": defaultdict(list)}  # player -> list of (date, won, sets, tournament, opp)
    h2h = {"ATP": defaultdict(lambda: [0, 0]), "WTA": defaultdict(lambda: [0, 0])}  # (a,b) sorted -> wins

    by_date = defaultdict(list)
    for m in played:
        by_date[m["date"]].append(m)

    out = []
    for d in sorted(by_date):
        day = by_date[d]
        # ---- snapshot features (state reflects matches strictly before d)
        for m in day:
            tour = m["tour"]
            w, l = m["winner"], m["loser"]
            # symmetric orientation: A = alphabetically first name (independent of outcome)
            if w <= l:
                a, b, y = w, l, 1
                ra, rb = m["wrank"], m["lrank"]
                oa_ps, ob_ps, oa_b, ob_b = m["psw"], m["psl"], m["b365w"], m["b365l"]
            else:
                a, b, y = l, w, 0
                ra, rb = m["lrank"], m["wrank"]
                oa_ps, ob_ps, oa_b, ob_b = m["psl"], m["psw"], m["b365l"], m["b365w"]
            surf = m["surface"] if m["surface"] in SURFACES else "Hard"

            def form(p):
                h = hist[tour][p]
                last10 = h[-10:]
                wr = np.mean([x[1] for x in last10]) if last10 else 0.5
                n10 = len(last10)
                if h:
                    dsl = (d - h[-1][0]).days
                else:
                    dsl = 60
                m7 = s7 = 0
                for x in reversed(h):
                    if (d - x[0]).days <= 7:
                        m7 += 1
                        s7 += x[2]
                    else:
                        break
                tm = ts = 0
                for x in reversed(h):
                    if (d - x[0]).days > 21:
                        break
                    if x[3] == m["tournament"] and x[4] == m["season"]:
                        tm += 1
                        ts += x[2]
                return wr, n10, min(dsl, 60), m7, s7, tm, ts

            fa, fb = form(a), form(b)
            key = (a, b)
            hh = h2h[tour][key]
            h2h_diff = hh[0] - hh[1]
            ea, eb = elo[tour][a], elo[tour][b]
            sa, sb = selo[tour][surf][a], selo[tour][surf][b]
            lra = math.log(ra) if ra and ra > 0 else math.log(500.0)
            lrb = math.log(rb) if rb and rb > 0 else math.log(500.0)
            feat = dict(
                elo_diff=(ea - eb) / 100.0,
                selo_diff=(sa - sb) / 100.0,
                blend_diff=(0.5 * (ea + sa) - 0.5 * (eb + sb)) / 100.0,
                form10_diff=fa[0] - fb[0],
                dsl_diff=(math.log1p(fa[2]) - math.log1p(fb[2])),
                m7_diff=fa[3] - fb[3],
                s7_diff=fa[4] - fb[4],
                tm_diff=fa[5] - fb[5],
                ts_diff=fa[6] - fb[6],
                logrank_diff=lrb - lra,  # positive => A better ranked
                h2h_diff=h2h_diff,
                min_hist=min(len(hist[tour][a]), len(hist[tour][b])),
                surf_hard=1.0 if surf == "Hard" else 0.0,
                surf_clay=1.0 if surf == "Clay" else 0.0,
                surf_grass=1.0 if surf == "Grass" else 0.0,
                best_of_5=1.0 if m["best_of"] == 5 else 0.0,
            )
            p_elo = 1.0 / (1.0 + 10 ** (-(ea - eb) / 400.0))
            p_blend = 1.0 / (1.0 + 10 ** (-(0.5 * (ea + sa) - 0.5 * (eb + sb)) / 400.0))
            rec = dict(m)
            rec.update(a=a, b=b, y=y, rank_a=ra, rank_b=rb, surf=surf,
                       odds_ps=(oa_ps, ob_ps), odds_b365=(oa_b, ob_b),
                       feat=feat, p_elo=p_elo, p_blend=p_blend,
                       sets_completed=completed_sets(m["sets"]),
                       retired=(m["comment"] == "Retired"))
            out.append(rec)
        # ---- update state with all matches of date d
        for m in day:
            tour = m["tour"]
            w, l = m["winner"], m["loser"]
            surf = m["surface"] if m["surface"] in SURFACES else "Hard"
            ew, el_ = elo[tour][w], elo[tour][l]
            pw = 1.0 / (1.0 + 10 ** (-(ew - el_) / 400.0))
            kw, kl = k_factor(elo_n[tour][w]), k_factor(elo_n[tour][l])
            elo[tour][w] = ew + kw * (1 - pw)
            elo[tour][l] = el_ - kl * (1 - pw)
            elo_n[tour][w] += 1
            elo_n[tour][l] += 1
            sw, sl = selo[tour][surf][w], selo[tour][surf][l]
            ps = 1.0 / (1.0 + 10 ** (-(sw - sl) / 400.0))
            kw, kl = k_factor(selo_n[tour][surf][w]), k_factor(selo_n[tour][surf][l])
            selo[tour][surf][w] = sw + kw * (1 - ps)
            selo[tour][surf][l] = sl - kl * (1 - ps)
            selo_n[tour][surf][w] += 1
            selo_n[tour][surf][l] += 1
            ns = (m["wsets"] or 0) + (m["lsets"] or 0)
            if ns == 0:
                ns = len(m["sets"]) or 2
            hist[tour][w].append((d, 1, ns, m["tournament"], m["season"]))
            hist[tour][l].append((d, 0, ns, m["tournament"], m["season"]))
            key = (w, l) if w <= l else (l, w)
            h2h[tour][key][0 if w <= l else 1] += 1
    return out


FEATS = ["elo_diff", "selo_diff", "form10_diff", "dsl_diff", "m7_diff", "s7_diff", "tm_diff", "ts_diff",
         "logrank_diff", "h2h_diff", "surf_clay", "surf_grass", "best_of_5"]


# ----------------------------------------------------------------------------- odds maths
def power_devig(o1, o2):
    q1, q2 = 1.0 / o1, 1.0 / o2
    if abs(q1 + q2 - 1.0) < 1e-12:
        return q1
    lo, hi = 0.01, 20.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if q1 ** mid + q2 ** mid > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    a, b = q1 ** k, q2 ** k
    return a / (a + b)


# ----------------------------------------------------------------------------- models
def fit_logit(X, y, offset=None, l2=1.0):
    n, p = X.shape
    off = np.zeros(n) if offset is None else offset

    def f(w):
        z = off + X @ w
        ll = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * l2 * np.sum(w[1:] ** 2)
        g = X.T @ (expit(z) - y)
        g[1:] += l2 * w[1:]
        return ll, g

    res = minimize(f, np.zeros(p), jac=True, method="L-BFGS-B")
    return res.x


class Standardizer:
    def fit(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-9
        return self

    def t(self, X):
        return np.hstack([np.ones((len(X), 1)), (X - self.mu) / self.sd])


LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                  verbose=-1, num_threads=1, seed=SEED, deterministic=True)


def fit_lgb(Xtr, ytr, Xva, yva, init_tr=None, init_va=None):
    dtr = lgb.Dataset(Xtr, ytr, init_score=init_tr)
    dva = lgb.Dataset(Xva, yva, init_score=init_va, reference=dtr)
    booster = lgb.train(LGB_PARAMS, dtr, num_boost_round=3000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
    return booster


def walk_forward(rows):
    """Adds predictions. Training uses completed (non-retired) matches with Pinnacle odds in seasons < S,
    last training season as early-stopping validation for LightGBM."""
    for r in rows:
        r["x"] = np.array([r["feat"][f] for f in FEATS], dtype=float)
    preds = {}
    for S in OOS_YEARS:
        for tour in ("ATP", "WTA"):
            tr_all = [r for r in rows if r["tour"] == tour and r["season"] < S and not r["retired"]
                      and r["p_pin"] is not None]
            seasons = sorted(set(r["season"] for r in tr_all))
            va_season = seasons[-1]
            tr = [r for r in tr_all if r["season"] < va_season]
            va = [r for r in tr_all if r["season"] == va_season]
            te = [r for r in rows if r["tour"] == tour and r["season"] == S]
            Xtr = np.vstack([r["x"] for r in tr]); ytr = np.array([r["y"] for r in tr], float)
            Xva = np.vstack([r["x"] for r in va]); yva = np.array([r["y"] for r in va], float)
            Xte = np.vstack([r["x"] for r in te])
            sc = Standardizer().fit(Xtr)
            # pure logistic
            w = fit_logit(sc.t(Xtr), ytr)
            p_lr = expit(sc.t(Xte) @ w)
            # pure lgbm
            bst = fit_lgb(Xtr, ytr, Xva, yva)
            p_gb = bst.predict(Xte, num_iteration=bst.best_iteration)
            # residual logistic (offset = logit P_pin); matches without P_pin get NaN
            mtr = np.array([True] * len(tr))
            off_tr = logit(np.clip([r["p_pin"] for r in tr], 1e-4, 1 - 1e-4))
            wr = fit_logit(sc.t(Xtr), ytr, offset=off_tr)
            off_te = np.array([logit(min(max(r["p_pin"], 1e-4), 1 - 1e-4)) if r["p_pin"] is not None else np.nan
                               for r in te])
            p_rlr = expit(off_te + sc.t(Xte) @ wr)
            off_va = logit(np.clip([r["p_pin"] for r in va], 1e-4, 1 - 1e-4))
            bstr = fit_lgb(Xtr, ytr, Xva, yva, init_tr=off_tr, init_va=off_va)
            raw = bstr.predict(Xte, num_iteration=bstr.best_iteration, raw_score=True)
            p_rgb = expit(off_te + raw)
            for i, r in enumerate(te):
                r["p_lr"] = float(p_lr[i]); r["p_gb"] = float(p_gb[i])
                r["p_rlr"] = float(p_rlr[i]); r["p_rgb"] = float(p_rgb[i])
            print(f"  fit {tour} {S}: train {len(tr)} val {len(va)} (season {va_season}) test {len(te)} "
                  f"lgb_it {bst.best_iteration} res_lgb_it {bstr.best_iteration}", flush=True)


# ----------------------------------------------------------------------------- evaluation helpers
def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cluster_boot_ratio(num, den, clusters, n_boot=N_BOOT, seed=SEED):
    """Bootstrap mean(num)/mean(den) resampling clusters. den may be None (=> count)."""
    num = np.asarray(num, float)
    den = np.ones_like(num) if den is None else np.asarray(den, float)
    uc, inv = np.unique(np.asarray(clusters), return_inverse=True)
    cn = np.bincount(inv, weights=num, minlength=len(uc))
    cd = np.bincount(inv, weights=den, minlength=len(uc))
    rng = np.random.default_rng(seed)
    stats = []
    C = len(uc)
    for _ in range(n_boot):
        idx = rng.integers(0, C, C)
        d = cd[idx].sum()
        stats.append(cn[idx].sum() / d if d > 0 else np.nan)
    stats = np.array(stats)
    point = num.sum() / den.sum() if den.sum() > 0 else float("nan")
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return dict(est=float(point), lo=float(lo), hi=float(hi), n=int(den.sum()), clusters=int(C))


def bet_returns(rows, p_key, book, thr):
    """Flat 1-unit bets. Returns list of (profit, cluster, row, side)."""
    out = []
    for r in rows:
        p = r.get(p_key)
        if p is None or (isinstance(p, float) and math.isnan(p)):
            continue
        oa, ob = r["odds_ps"] if book == "ps" else r["odds_b365"]
        if oa is None or ob is None:
            continue
        eva, evb = p * oa - 1.0, (1 - p) * ob - 1.0
        if max(eva, evb) <= thr:
            continue
        if eva >= evb:
            profit = (oa - 1.0) if r["y"] == 1 else -1.0
            side = "A"
        else:
            profit = (ob - 1.0) if r["y"] == 0 else -1.0
            side = "B"
        out.append((profit, r["cluster"], r, side))
    return out


def roi_summary(bets):
    if not bets:
        return dict(est=float("nan"), lo=float("nan"), hi=float("nan"), n=0, clusters=0, profit=0.0)
    prof = [b[0] for b in bets]
    cl = [b[1] for b in bets]
    s = cluster_boot_ratio(prof, None, cl)
    s["profit"] = float(np.sum(prof))
    s["hit"] = float(np.mean([p > 0 for p in prof]))
    return s


def ll_diff(rows, key_a, key_b="p_pin"):
    d = [logloss(r[key_a], r["y"]) - logloss(r[key_b], r["y"]) for r in rows]
    return cluster_boot_ratio(d, None, [r["cluster"] for r in rows])


def ll_mean(rows, key):
    return float(np.mean([logloss(r[key], r["y"]) for r in rows]))



# ----------------------------------------------------------------------------- extra diagnostics
def diagnostics(rows):
    oos = [r for r in rows if r["season"] in OOS_YEARS]
    D = {}
    keys = Counter((r["tour"], r["date"], r["winner"], r["loser"]) for r in rows)
    D["duplicate_match_keys"] = int(sum(v - 1 for v in keys.values() if v > 1))
    cov = {}
    for yy in OOS_YEARS:
        s = [r for r in oos if r["season"] == yy]
        cov[yy] = dict(played=len(s), with_pin=sum(r["p_pin"] is not None for r in s),
                       with_b365=sum(bool(r["odds_b365"][0] and r["odds_b365"][1]) for r in s),
                       ATP=sum(r["tour"] == "ATP" for r in s), WTA=sum(r["tour"] == "WTA" for r in s))
    D["oos_coverage"] = cov

    def b365_bets(sub, thr):
        out = []
        for r in sub:
            pa = r["p_pin"]; oa, ob = r["odds_b365"]
            ea, eb = pa * oa - 1, (1 - pa) * ob - 1
            if max(ea, eb) <= thr:
                continue
            if ea >= eb:
                prof = (oa - 1) if r["y"] == 1 else -1.0; so, spo = oa, r["odds_ps"][0]
            else:
                prof = (ob - 1) if r["y"] == 0 else -1.0; so, spo = ob, r["odds_ps"][1]
            out.append((prof, r["cluster"], r, so, spo))
        return out

    for ret_mode in ("excl_ret", "incl_ret"):
        base = [r for r in oos if r["p_pin"] is not None and r["odds_b365"][0] and r["odds_b365"][1]
                and (ret_mode == "incl_ret" or not r["retired"])]
        dd = {}
        dd["pin_fav_agrees_b365_fav"] = float(np.mean(
            [(r["p_pin"] > 0.5) == ((1 / r["odds_b365"][0]) > (1 / r["odds_b365"][1])) for r in base]))
        for thr in (0.0, 0.02):
            b = b365_bets(base, thr)
            t = {}
            ratios = np.array([x[3] / x[4] for x in b])
            t["ratio_b365_over_ps_percentiles_1_5_25_50_75_95_99"] = [float(v) for v in np.percentile(ratios, [1, 5, 25, 50, 75, 95, 99])]
            ext = [x for x in b if x[3] / x[4] > 1.5 or x[3] / x[4] < 0.67]
            t["extreme_ratio"] = roi_summary([(x[0], x[1]) for x in ext])
            t["extreme_ratio_cases"] = [
                dict(tour=x[2]["tour"], date=str(x[2]["date"]), tournament=x[2]["tournament"], a=x[2]["a"], b=x[2]["b"],
                     y=x[2]["y"], ps=x[2]["odds_ps"], b365=x[2]["odds_b365"], profit=x[0]) for x in ext]
            t["excl_extreme_ratio"] = roi_summary([(x[0], x[1]) for x in b if not (x[3] / x[4] > 1.5 or x[3] / x[4] < 0.67)])
            t["excl_ratio_gt_1.25"] = roi_summary([(x[0], x[1]) for x in b if x[3] / x[4] <= 1.25])
            for tour, tg in (("WTA", "250"), ("ATP", "500")):
                sb = [x for x in b if x[2]["tour"] == tour and x[2]["tier_grp"] == tg]
                t[f"{tour}|{tg}"] = roi_summary([(x[0], x[1]) for x in sb])
                t[f"{tour}|{tg}|by_year"] = {yy: roi_summary([(x[0], x[1]) for x in sb if x[2]["season"] == yy])
                                             for yy in OOS_YEARS}
            dd[f"thr{thr:.2f}"] = t
        # favourite-longshot: flat backing each side at B365 by Pinnacle-probability bucket
        buckets = []
        for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)]:
            items = []
            for r in base:
                for side in (0, 1):
                    p = r["p_pin"] if side == 0 else 1 - r["p_pin"]
                    if lo <= p < hi:
                        o = r["odds_b365"][side]
                        win = (r["y"] == 1) if side == 0 else (r["y"] == 0)
                        oa, ob = r["odds_b365"]
                        pb = (1 / o) / (1 / oa + 1 / ob)
                        items.append((p, float(win), pb, (o - 1) if win else -1.0, r["cluster"]))
            if items:
                buckets.append(dict(lo=lo, hi=hi, n=len(items), pin=float(np.mean([i[0] for i in items])),
                                    actual=float(np.mean([i[1] for i in items])),
                                    b365_prop=float(np.mean([i[2] for i in items])),
                                    roi=roi_summary([(i[3], i[4]) for i in items])))
        dd["fav_longshot_buckets"] = buckets
        D[ret_mode] = dd
    return D


# ----------------------------------------------------------------------------- main
def main():
    recs, sources = load_all()
    res = {"sources": sources}
    # data audit
    audit = {}
    for tour in ("ATP", "WTA"):
        for y in YEARS:
            sub = [m for m in recs if m["tour"] == tour and m["season"] == y]
            audit[f"{tour}_{y}"] = dict(rows=len(sub), comments=dict(Counter(m["comment"] for m in sub)),
                                        pinnacle=sum(1 for m in sub if m["psw"] and m["psl"]),
                                        b365=sum(1 for m in sub if m["b365w"] and m["b365l"]),
                                        first=str(min(m["date"] for m in sub if m["date"])),
                                        last=str(max(m["date"] for m in sub if m["date"])))
    res["audit"] = audit
    rows = build_features(recs)
    for r in rows:
        oa, ob = r["odds_ps"]
        r["p_pin"] = power_devig(oa, ob) if oa and ob else None
        r["cluster"] = f"{r['tour']}|{r['season']}|{r['tournament']}"
    print("played matches (excl walkovers etc):", len(rows), flush=True)
    res["n_played"] = len(rows)
    res["n_played_by_tour"] = dict(Counter(r["tour"] for r in rows))
    walk_forward(rows)

    oos = [r for r in rows if r["season"] in OOS_YEARS]
    res["n_oos_played"] = len(oos)
    res["n_oos_by_tour"] = dict(Counter(r["tour"] for r in oos))

    # ---------------- Test A
    A = {}
    models = ["p_elo", "p_blend", "p_lr", "p_gb", "p_rlr", "p_rgb"]
    for ret_mode in ("excl_ret", "incl_ret"):
        base = [r for r in oos if r["p_pin"] is not None and (ret_mode == "incl_ret" or not r["retired"])]
        for scope in ("ALL", "ATP", "WTA"):
            sub = [r for r in base if scope == "ALL" or r["tour"] == scope]
            blk = dict(n=len(sub), ll_pin=ll_mean(sub, "p_pin"))
            for mk in models:
                blk[mk] = dict(ll=ll_mean(sub, mk), diff_vs_pin=ll_diff(sub, mk))
            # market benchmark accuracy
            blk["pin_acc"] = float(np.mean([(r["p_pin"] > 0.5) == (r["y"] == 1) for r in sub]))
            for mk in models:
                blk[mk]["acc"] = float(np.mean([(r[mk] > 0.5) == (r["y"] == 1) for r in sub]))
            # ROI
            roi = {}
            for mk in models:
                for book in ("ps", "b365"):
                    for thr in (0.0, 0.02, 0.04, 0.06):
                        roi[f"{mk}|{book}|{thr:.2f}"] = roi_summary(bet_returns(sub, mk, book, thr))
            blk["roi"] = roi
            # by year log-loss diff for main models
            byyear = {}
            for yy in OOS_YEARS:
                s2 = [r for r in sub if r["season"] == yy]
                if len(s2) < 20:
                    continue
                byyear[yy] = {mk: ll_diff(s2, mk) for mk in models}
                byyear[yy]["n"] = len(s2)
            blk["by_year"] = byyear
            A[f"{ret_mode}|{scope}"] = blk
            print(f"Test A {ret_mode} {scope}: n={len(sub)} ll_pin={blk['ll_pin']:.5f} " +
                  " ".join(f"{mk}={blk[mk]['ll']:.5f}" for mk in models), flush=True)
    res["testA"] = A

    # ---------------- Test B: Bet365 vs Pinnacle fair prob, single book
    B = {}
    for ret_mode in ("excl_ret", "incl_ret", "b365_rules"):
        if ret_mode == "excl_ret":
            base = [r for r in oos if not r["retired"]]
        elif ret_mode == "incl_ret":
            base = list(oos)
        else:
            # Bet365: retirement settled if at least one set completed, otherwise void
            base = [r for r in oos if (not r["retired"]) or r["sets_completed"] >= 1]
        base = [r for r in base if r["p_pin"] is not None and r["odds_b365"][0] and r["odds_b365"][1]]
        for r in base:
            pa = r["p_pin"]
            oa, ob = r["odds_b365"]
            r["ev_b365_a"] = pa * oa - 1.0
            r["ev_b365_b"] = (1 - pa) * ob - 1.0

        def b365_bets(sub, thr):
            out = []
            for r in sub:
                ea, eb = r["ev_b365_a"], r["ev_b365_b"]
                if max(ea, eb) <= thr:
                    continue
                if ea >= eb:
                    prof = (r["odds_b365"][0] - 1) if r["y"] == 1 else -1.0
                    side_p = r["p_pin"]; side_odds = r["odds_b365"][0]
                    side_ps = r["odds_ps"][0]
                else:
                    prof = (r["odds_b365"][1] - 1) if r["y"] == 0 else -1.0
                    side_p = 1 - r["p_pin"]; side_odds = r["odds_b365"][1]
                    side_ps = r["odds_ps"][1]
                out.append((prof, r["cluster"], r, side_p, side_odds, side_ps))
            return out

        blk = dict(n=len(base))
        thr_res = {}
        for thr in (0.0, 0.01, 0.02, 0.03, 0.05):
            bets = b365_bets(base, thr)
            thr_res[f"{thr:.2f}"] = roi_summary([(b[0], b[1]) for b in bets])
        blk["thresholds"] = thr_res
        # segments at thresholds 0% and 2%
        segs = {}
        for thr in (0.0, 0.02):
            bets = b365_bets(base, thr)
            def seg_roi(f):
                return roi_summary([(b[0], b[1]) for b in bets if f(b)])
            s = {}
            for tour in ("ATP", "WTA"):
                s[f"tour={tour}"] = seg_roi(lambda b, tour=tour: b[2]["tour"] == tour)
            for tg in ("Grand Slam", "Masters/1000", "500", "250", "Finals"):
                s[f"tier={tg}"] = seg_roi(lambda b, tg=tg: b[2]["tier_grp"] == tg)
            for tour in ("ATP", "WTA"):
                for tg in ("Grand Slam", "Masters/1000", "500", "250"):
                    s[f"{tour}|{tg}"] = seg_roi(lambda b, tour=tour, tg=tg: b[2]["tour"] == tour and b[2]["tier_grp"] == tg)
            s["favorite"] = seg_roi(lambda b: b[3] > 0.5)
            s["underdog"] = seg_roi(lambda b: b[3] < 0.5)
            s["heavy_fav(p>=0.8)"] = seg_roi(lambda b: b[3] >= 0.8)
            s["longshot(p<=0.2)"] = seg_roi(lambda b: b[3] <= 0.2)
            for yy in OOS_YEARS:
                s[f"year={yy}"] = seg_roi(lambda b, yy=yy: b[2]["season"] == yy)
            for surf in SURFACES:
                s[f"surface={surf}"] = seg_roi(lambda b, surf=surf: b[2]["surf"] == surf)
            # stale / outlier check: B365 price vs Pinnacle price on the bet side
            s["b365_within_2pct_of_ps"] = seg_roi(lambda b: abs(b[4] / b[5] - 1) <= 0.02)
            s["b365_2to5pct_above_ps"] = seg_roi(lambda b: 0.02 < b[4] / b[5] - 1 <= 0.05)
            s["b365_5to10pct_above_ps"] = seg_roi(lambda b: 0.05 < b[4] / b[5] - 1 <= 0.10)
            s["b365_gt10pct_above_ps"] = seg_roi(lambda b: b[4] / b[5] - 1 > 0.10)
            # retired only
            s["retired_only"] = seg_roi(lambda b: b[2]["retired"])
            segs[f"{thr:.2f}"] = s
        blk["segments"] = segs
        # retired diagnostics
        rets = [r for r in oos if r["retired"]]
        blk["retired_diag"] = dict(
            n_retired_oos=len(rets),
            n_retired_0_sets=sum(1 for r in rets if r["sets_completed"] == 0),
            n_retired_with_pin_b365=sum(1 for r in rets if r["p_pin"] is not None and r["odds_b365"][0] and r["odds_b365"][1]),
        )
        # closing-line sanity: flat bet every B365 favourite / all B365 bets baseline
        allb = []
        for r in base:
            oa, ob = r["odds_b365"]
            for side in (0, 1):
                o = oa if side == 0 else ob
                win = (r["y"] == 1) if side == 0 else (r["y"] == 0)
                allb.append(((o - 1) if win else -1.0, r["cluster"]))
        blk["baseline_bet_both_sides_b365"] = roi_summary(allb)
        # margin comparison
        mg_ps = [1 / r["odds_ps"][0] + 1 / r["odds_ps"][1] - 1 for r in base]
        mg_b = [1 / r["odds_b365"][0] + 1 / r["odds_b365"][1] - 1 for r in base]
        blk["mean_overround_pin"] = float(np.mean(mg_ps))
        blk["mean_overround_b365"] = float(np.mean(mg_b))
        # log-loss of B365 proportional devig vs Pinnacle power devig
        llb = []
        for r in base:
            oa, ob = r["odds_b365"]
            pb = (1 / oa) / (1 / oa + 1 / ob)
            llb.append(logloss(pb, r["y"]) - logloss(r["p_pin"], r["y"]))
        blk["ll_b365_prop_minus_pin"] = cluster_boot_ratio(llb, None, [r["cluster"] for r in base])
        B[ret_mode] = blk
        print(f"Test B {ret_mode}: n={len(base)} " + " ".join(
            f"thr{k}: {v['est']*100:.2f}% [{v['lo']*100:.2f},{v['hi']*100:.2f}] n={v['n']}" for k, v in thr_res.items()),
            flush=True)
    res["testB"] = B

    # retired settlement sanity: how often does the pre-retirement leader (by sets) lose? (info only)
    res["diagnostics"] = diagnostics(rows)
    with open(os.path.join(DATA, "results.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print("wrote", os.path.join(DATA, "results.json"))


if __name__ == "__main__":
    main()

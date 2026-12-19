#!/usr/bin/env python3
"""Train a next-candle direction model on BTCUSDT 5m data plus other timeframes.

Label: 1 if the next 5m candle closes above the current 5m close, else 0.
All timeframes are built from 1m candles, so they line up exactly.
At each 5m close, a higher or lower timeframe contributes only its last CLOSED candle,
so nothing from the future leaks into a feature.
Two feature sets are tested with walk-forward blocks (5m only, and 5m plus other
timeframes). The one with the better out-of-sample log loss is exported.
"""
import argparse
import datetime as dt
import io
import json
import sys
import zipfile

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

SYMBOL = "BTCUSDT"
BASE = "https://data.binance.vision/data/futures/um"
FEE_BP = 5.0                      # taker fee per side, basis points (0.05%)
WARMUP_MS = 90 * 86400 * 1000     # first 90 days are skipped so daily indicators settle
EMBARGO_MS = 3 * 300_000          # gap between train and test data
BLOCK_MS = 30 * 24 * 3600 * 1000  # one test block = 30 days
N_BLOCKS = 4
COLS = ["t", "o", "h", "l", "c", "v", "ct", "qv", "n", "tbv", "tbqv", "ig"]

BASE_FEATS = ["ret1", "ret2", "ret3", "ret5", "ret10", "ret20",
              "d_e7", "d_e25", "d_e99", "e7_e25", "e25_e99",
              "rsi6", "rsi14", "macd_dif", "macd_hist", "pctb", "bw",
              "st_dir", "st_dist", "obv_dev",
              "body", "cloc", "upw", "loww", "range_bp", "atr14", "vol_ratio", "hour",
              "d_e3", "e3_e7"]
TFS = [("m1", 1), ("m3", 3), ("m15", 15), ("m30", 30), ("h1", 60), ("h4", 240), ("d1", 1440)]
TF_FEATS = ["ret1", "d_e25", "e7_e25", "rsi14", "macd_hist", "pctb", "bw"]
TF_COLS = [f"{n}_{c}" for n, _ in TFS for c in TF_FEATS]
FEATS = BASE_FEATS + TF_COLS
PARAMS = dict(objective="binary", metric="binary_logloss", learning_rate=0.03,
              num_leaves=15, min_data_in_leaf=500, feature_fraction=0.7,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
              verbose=-1, seed=7, deterministic=True, force_row_wise=True)


# ---------------------------------------------------------------- data
def read_zip(url):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=120)
        except requests.RequestException as e:
            print(f"  network error {e}", file=sys.stderr)
            continue
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            print(f"  HTTP {r.status_code} for {url}", file=sys.stderr)
            return None
        z = zipfile.ZipFile(io.BytesIO(r.content))
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, header=None, names=COLS)
        df = df[pd.to_numeric(df["t"], errors="coerce").notna()].copy()
        for c in COLS:
            df[c] = pd.to_numeric(df[c])
        df["t"] = df["t"].astype("int64")
        if df["t"].iloc[0] > 10**14:      # microsecond timestamps
            df["t"] //= 1000
        return df[["t", "o", "h", "l", "c", "v"]]
    return None


def load_month(y, m, today):
    d = read_zip(f"{BASE}/monthly/klines/{SYMBOL}/1m/{SYMBOL}-1m-{y}-{m:02d}.zip")
    if d is not None:
        return [d]
    out, day = [], dt.date(y, m, 1)           # monthly file not published yet: use daily files
    while day.month == m and day < today:
        x = read_zip(f"{BASE}/daily/klines/{SYMBOL}/1m/{SYMBOL}-1m-{day.isoformat()}.zip")
        if x is not None:
            out.append(x)
        day += dt.timedelta(days=1)
    return out


def load_history(months):
    today = dt.datetime.now(dt.timezone.utc).date()
    idx0 = today.year * 12 + today.month - 1
    frames = []
    for k in range(months, -1, -1):
        y, m0 = divmod(idx0 - k, 12)
        got = load_month(y, m0 + 1, today)
        print(f"{y}-{m0 + 1:02d}: {sum(len(g) for g in got)} one-minute candles", flush=True)
        frames += got
    if not frames:
        sys.exit("No data downloaded. Check that data.binance.vision is reachable.")
    df = pd.concat(frames).drop_duplicates("t").sort_values("t").reset_index(drop=True)
    gaps = int((np.diff(df["t"].to_numpy()) > 60_000).sum())
    print(f"Total {len(df)} one-minute candles, {gaps} gaps")
    return df


def resample(d1, mins):
    """Build mins-minute candles from 1m candles. Incomplete buckets are dropped."""
    if mins == 1:
        return d1.reset_index(drop=True)
    ms = mins * 60_000
    g = d1.groupby((d1["t"] // ms) * ms)
    out = g.agg(o=("o", "first"), h=("h", "max"), l=("l", "min"),
                c=("c", "last"), v=("v", "sum"), n=("t", "size"))
    out = out[out["n"] == mins].drop(columns="n")
    out.index.name = "t"
    return out.reset_index()


# ------------------------------------------------------------ features
def ewm(s, span):
    return s.ewm(span=span, adjust=False).mean()


def wilder(s, n):
    return s.ewm(alpha=1.0 / n, adjust=False).mean()


def rsi(c, n):
    d = c.diff()
    g, l = wilder(d.clip(lower=0), n), wilder((-d).clip(lower=0), n)
    return 100 - 100 / (1 + g / l)


def supertrend(h, l, c, n=44, m=3.0):
    N = len(c)
    tr = np.empty(N)
    tr[0] = h[0] - l[0]
    tr[1:] = np.maximum.reduce([h[1:] - l[1:], np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])])
    st, dirs = np.full(N, np.nan), np.zeros(N)
    atr, acc, fu, fl, d = np.nan, 0.0, None, None, 1
    for i in range(N):
        if i < n:
            acc += tr[i]
            if i < n - 1:
                continue
            atr = acc / n
        else:
            atr = (atr * (n - 1) + tr[i]) / n
        hl = (h[i] + l[i]) / 2
        bu, bl = hl + m * atr, hl - m * atr
        if fu is None:
            fu, fl, d = bu, bl, (1 if c[i] > hl else -1)
        else:
            fu = bu if (bu < fu or c[i - 1] > fu) else fu
            fl = bl if (bl > fl or c[i - 1] < fl) else fl
            if d == -1 and c[i] > fu:
                d = 1
            elif d == 1 and c[i] < fl:
                d = -1
        st[i] = fl if d == 1 else fu
        dirs[i] = d
    return st, dirs


def features(df):
    """Indicators on the 5m candles."""
    c, o, h, l, v = (df[k].astype(float) for k in ("c", "o", "h", "l", "v"))
    f = pd.DataFrame(index=df.index)
    for n in (1, 2, 3, 5, 10, 20):
        f[f"ret{n}"] = np.log(c / c.shift(n)) * 1e4
    e3, e7, e25, e99 = ewm(c, 3), ewm(c, 7), ewm(c, 25), ewm(c, 99)
    f["d_e7"], f["d_e25"], f["d_e99"] = (c / e7 - 1) * 1e4, (c / e25 - 1) * 1e4, (c / e99 - 1) * 1e4
    f["e7_e25"], f["e25_e99"] = (e7 / e25 - 1) * 1e4, (e25 / e99 - 1) * 1e4
    f["d_e3"], f["e3_e7"] = (c / e3 - 1) * 1e4, (e3 / e7 - 1) * 1e4
    f["rsi6"], f["rsi14"] = rsi(c, 6), rsi(c, 14)
    dif = ewm(c, 12) - ewm(c, 26)
    dea = ewm(dif, 9)
    f["macd_dif"], f["macd_hist"] = dif / c * 1e4, (dif - dea) / c * 1e4
    mid, sd = c.rolling(44).mean(), c.rolling(44).std(ddof=0)
    up, dn = mid + 2 * sd, mid - 2 * sd
    f["pctb"], f["bw"] = (c - dn) / (up - dn), (up - dn) / mid * 1e4
    st, sdir = supertrend(h.to_numpy(), l.to_numpy(), c.to_numpy())
    f["st_dir"], f["st_dist"] = sdir, (c - st) / c * 1e4
    obv = (np.sign(c.diff()).fillna(0) * v).cumsum()
    vma = v.rolling(20).mean()
    f["obv_dev"] = (obv - ewm(obv, 20)) / vma
    rng = h - l
    safe = rng.where(rng > 0)
    f["body"] = ((c - o) / safe).fillna(0)
    f["cloc"] = ((c - l) / safe).fillna(0)
    f["upw"] = ((h - np.maximum(o, c)) / safe).fillna(0)
    f["loww"] = ((np.minimum(o, c) - l) / safe).fillna(0)
    f["range_bp"] = rng / c * 1e4
    pc = c.shift(1)
    tr = pd.concat([rng, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr14"] = tr.rolling(14).mean() / c * 1e4
    f["vol_ratio"] = v / vma
    f["hour"] = (df["t"] // 3600000) % 24
    return f[BASE_FEATS].astype(float)


def tf_indicators(d):
    """Indicators on one timeframe's candles, including Bollinger (44, 2)."""
    c = d["c"].astype(float)
    e7, e25 = ewm(c, 7), ewm(c, 25)
    dif = ewm(c, 12) - ewm(c, 26)
    dea = ewm(dif, 9)
    mid, sd = c.rolling(44).mean(), c.rolling(44).std(ddof=0)
    up, dn = mid + 2 * sd, mid - 2 * sd
    return pd.DataFrame({"ret1": np.log(c / c.shift(1)) * 1e4,
                         "d_e25": (c / e25 - 1) * 1e4,
                         "e7_e25": (e7 / e25 - 1) * 1e4,
                         "rsi14": rsi(c, 14),
                         "macd_hist": (dif - dea) / c * 1e4,
                         "pctb": (c - dn) / (up - dn),
                         "bw": (up - dn) / mid * 1e4})


def build_features(df5, tfs):
    """tfs: {name: (minutes, candles)}. Each 5m row gets the last timeframe candle
    that had already closed when the 5m candle closed."""
    f = features(df5)
    close5 = df5["t"].to_numpy() + 300_000
    for name, mins in TFS:
        if name not in tfs:
            for col in TF_FEATS:
                f[f"{name}_{col}"] = np.nan
            continue
        d = tfs[name][1]
        ind = tf_indicators(d)
        ends = d["t"].to_numpy() + mins * 60_000
        idx = np.searchsorted(ends, close5, side="right") - 1
        ok = idx >= 0
        for col in TF_FEATS:
            vals = ind[col].to_numpy()
            f[f"{name}_{col}"] = np.where(ok, vals[np.clip(idx, 0, None)], np.nan)
    return f[FEATS].astype(float)


# ------------------------------------------------------------ training
def fit(X, y):
    cut = int(len(X) * 0.9)
    dtr = lgb.Dataset(X.iloc[:cut], y[:cut])
    dva = lgb.Dataset(X.iloc[cut:], y[cut:], reference=dtr)
    m = lgb.train(PARAMS, dtr, num_boost_round=800, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(50, verbose=False)])
    return m, int(m.best_iteration or m.current_iteration())


def walk_forward(X, y, ret, t, cols):
    """Each block is tested on data newer than everything the model trained on."""
    end = int(t.max())
    P, Y, R, folds = [], [], [], []
    for b in range(N_BLOCKS, 0, -1):
        ts, te = end - b * BLOCK_MS, end - (b - 1) * BLOCK_MS
        te_mask = (t >= ts) & ((t < te) if b > 1 else (t <= te))
        tr_mask = t < ts - EMBARGO_MS
        if te_mask.sum() < 500 or tr_mask.sum() < 20000:
            print(f"  skipping block {b}: not enough data")
            continue
        m, it = fit(X.loc[tr_mask, cols].reset_index(drop=True), y[tr_mask])
        p = m.predict(X.loc[te_mask, cols], num_iteration=it)
        P.append(p), Y.append(y[te_mask]), R.append(ret[te_mask])
        acc = float(((p > 0.5) == y[te_mask]).mean())
        day = dt.datetime.fromtimestamp(ts / 1000, dt.timezone.utc).date().isoformat()
        folds.append((day, int(te_mask.sum()), acc, it))
        print(f"  block starting {day}: {te_mask.sum()} candles, hit rate {acc:.3f}, trees {it}", flush=True)
    if not P:
        sys.exit("Not enough history for walk-forward testing. Increase --months.")
    return np.concatenate(P), np.concatenate(Y), np.concatenate(R), folds


def oos(p, y):
    n = len(y)
    acc = float(((p > 0.5) == y).mean())
    ll = float(-np.mean(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))))
    return n, acc, float(1.96 * np.sqrt(0.25 / n)), ll


def table_rows(p, y, ret):
    rows = []
    for edge in (0.0, 0.02, 0.04, 0.06, 0.08):
        m = np.abs(p - 0.5) >= edge
        k = int(m.sum())
        if k < 30:
            continue
        sig = np.where(p[m] > 0.5, 1.0, -1.0)
        gross = float((sig * ret[m]).mean())
        hit = float(((p[m] > 0.5) == y[m]).mean())
        rows.append((edge, k, hit, gross, gross - 2 * FEE_BP))
    return rows


def slim(node):
    if "leaf_value" in node:
        return {"v": node["leaf_value"]}
    assert node["decision_type"] == "<=", "unexpected split type"
    return {"f": node["split_feature"], "t": node["threshold"], "l": int(node["default_left"]),
            "a": slim(node["left_child"]), "b": slim(node["right_child"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=18)
    ap.add_argument("--feature-set", choices=["auto", "base", "all"], default="auto")
    a = ap.parse_args()
    if a.months < 9:
        sys.exit("Use at least 9 months of history (90 days warm-up plus walk-forward blocks).")

    d1 = load_history(a.months)
    tfs = {name: (mins, resample(d1, mins)) for name, mins in TFS}
    df5 = resample(d1, 5)
    print(f"5m candles: {len(df5)}")
    F = build_features(df5, tfs)
    c = df5["c"].to_numpy()
    nxt = np.r_[c[1:], np.nan]
    t_all = df5["t"].to_numpy()
    ok = (t_all >= t_all[0] + WARMUP_MS) & ~np.isnan(nxt) & (nxt != c) & F.notna().all(axis=1).to_numpy()
    X = F[ok].reset_index(drop=True)
    y = (nxt[ok] > c[ok]).astype(int)
    ret = (nxt[ok] / c[ok] - 1) * 1e4
    t = t_all[ok]
    print(f"Training rows: {len(X)}, share of up candles: {y.mean():.3f}")

    sets = [("5m indicators only", BASE_FEATS), ("5m plus other timeframes", FEATS)]
    if a.feature_set == "base":
        sets = sets[:1]
    elif a.feature_set == "all":
        sets = sets[1:]
    res = []
    for label, cols in sets:
        print(f"--- {label} ({len(cols)} features)", flush=True)
        p, yy, rr, folds = walk_forward(X, y, ret, t, cols)
        res.append(dict(label=label, cols=cols, p=p, y=yy, r=rr, folds=folds, st=oos(p, yy)))
    best = min(res, key=lambda r: r["st"][3])
    cols, p, yy, rr, folds = best["cols"], best["p"], best["y"], best["r"], best["folds"]
    n, acc, ci, ll = best["st"]
    rows = table_rows(p, yy, rr)

    # final model: same settings, trained on all rows with the tree count found by early stopping
    _, it = fit(X[cols], y)
    final = lgb.train(PARAMS, lgb.Dataset(X[cols], y), num_boost_round=it)
    imp = final.feature_importance("gain")
    imp = imp / imp.sum() * 100
    top = sorted(zip(cols, imp), key=lambda z: -z[1])[:10]

    # self-test data so the web app can prove its feature code matches this script
    use_tf = any(col in TF_COLS for col in cols)
    tail5 = df5.tail(600).reset_index(drop=True)
    tc = int(tail5["t"].iloc[-1]) + 300_000
    sub = {}
    if use_tf:
        for name, mins in TFS:
            d = tfs[name][1]
            sub[name] = (mins, d[d["t"] + mins * 60_000 <= tc].tail(250).reset_index(drop=True))
    Ft = build_features(tail5, sub)
    last = Ft[cols].iloc[[-1]]
    assert np.isfinite(last.to_numpy()).all(), "self-test row has missing values"
    selftest = {"candles": tail5[["t", "o", "h", "l", "c", "v"]].values.tolist(),
                "tf": {nm: {"mins": mins, "candles": d[["t", "o", "h", "l", "c", "v"]].values.tolist()}
                       for nm, (mins, d) in sub.items()},
                "features": {k: float(last[k].iloc[0]) for k in cols},
                "p": float(final.predict(last)[0])}
    dump = final.dump_model()
    out = {"features": cols,
           "trees": [slim(tr["tree_structure"]) for tr in dump["tree_info"]],
           "meta": {"trained_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                    "candles": int(len(df5)), "trees": it, "feature_set": best["label"],
                    "from": int(df5["t"].iloc[0]), "to": int(df5["t"].iloc[-1]),
                    "fee_bp_per_side": FEE_BP, "oos": {"acc": acc, "n": n}},
           "selftest": selftest}
    with open("model.json", "w") as f:
        json.dump(out, f, separators=(",", ":"), allow_nan=False)

    be = 1 / 1.85
    gen = out["meta"]["trained_at"]
    L = ["# Training report", "",
         f"Generated {gen} UTC. Data: {len(d1)} one-minute candles of {SYMBOL} futures "
         f"({pd.to_datetime(d1['t'].iloc[0], unit='ms').date()} to {pd.to_datetime(d1['t'].iloc[-1], unit='ms').date()}), "
         f"turned into 5m, 1m, 3m, 15m, 30m, 1h, 4h and 1d candles.", "",
         "## Does adding other timeframes help?", "",
         "| Feature set | Features | Hit rate | Margin of error | Log loss |", "|---|---|---|---|---|"]
    for r in res:
        n_, a_, c_, l_ = r["st"]
        L.append(f"| {r['label']} | {len(r['cols'])} | {a_ * 100:.2f}% | ±{c_ * 100:.2f}% | {l_:.4f} |")
    L += ["", "A coin flip scores a log loss of 0.6931. Lower is better, and a real improvement shows up as a "
              "clearly lower log loss, not just a slightly higher hit rate.",
          f"Exported to model.json: **{best['label']}**, chosen by lower out-of-sample log loss.", "",
          f"## Out-of-sample result for the exported set ({len(folds)} walk-forward blocks, {n} candles)", "",
          f"- Hit rate: **{acc * 100:.2f}%** (95% margin of error ±{ci * 100:.2f}%)",
          f"- Share of up candles in the test data: {yy.mean() * 100:.2f}%",
          f"- Break-even hit rate for a binary option paying 85%: {be * 100:.2f}%", "",
          "| Confidence filter | Candles | Hit rate | Avg gross, bp | Avg after fees, bp |",
          "|---|---|---|---|---|"]
    for edge, k, hit, g, net in rows:
        label = "All signals" if edge == 0 else f"Confidence {50 + edge * 100:.0f}% or more"
        L.append(f"| {label} | {k} | {hit * 100:.2f}% | {g:+.2f} | {net:+.2f} |")
    L += ["", f"Fees assumed: {FEE_BP:g} bp per side ({2 * FEE_BP:g} bp round trip). 1 bp = 0.01%.", ""]
    L.append("**Verdict:** " + (
        "the hit rate is above 50% by more than random noise on this test. Check the fee columns before trusting it."
        if acc - ci > 0.5 else
        "the hit rate cannot be told apart from a coin flip on this test."))
    if rows and all(r_[4] <= 0 for r_ in rows):
        L.append("After fees, no confidence level was profitable.")
    L += ["", "## Blocks", "", "| Block start | Candles | Hit rate | Trees |", "|---|---|---|---|"]
    L += [f"| {d} | {k} | {a_ * 100:.2f}% | {it_} |" for d, k, a_, it_ in folds]
    L += ["", "## Most used features (share of gain)", ""]
    L += [f"- {k}: {v:.1f}%" for k, v in top]
    text = "\n".join(L) + "\n"
    with open("report.md", "w") as f:
        f.write(text)
    print("\n" + text)


if __name__ == "__main__":
    main()

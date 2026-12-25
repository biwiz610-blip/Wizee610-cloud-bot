"""Wizee610 cloud bot: port of the optimized indicator, 5m and 15m, Telegram signals."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------- settings ----------
SYMBOLS = [s.strip() for s in os.getenv("SYMBOLS", "XAU/USD").split(",") if s.strip()]
MODE = os.getenv("MODE", "Trend flip")          # "Trend flip", "Liquidity sweep" or "Both"
BALANCE = float(os.getenv("BALANCE", "1000"))
RISK_PCT = float(os.getenv("RISK_PCT", "1.0"))
STATE_FILE = Path("state.json")


def parse_costs(raw):
    if ":" not in raw:
        return {"default": float(raw or 0)}
    costs = {"default": 0.0}
    for part in raw.split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            costs[k.strip()] = float(v.strip())
    return costs


COSTS = parse_costs(os.getenv("COST", "0"))

PRESETS = {
    "5min": dict(tag="5M", sec=300, min_score=4, mult=3.0, cooldown=6, htf="20min", lock="60min"),
    "15min": dict(tag="15M", sec=900, min_score=3, mult=2.5, cooldown=3, htf="60min", lock="240min"),
}
ADX_MIN, MAX_DIST, HUGE, MAX_RISK, MIN_RISK = 20.0, 2.5, 2.0, 3.0, 0.5
RR = (1.0, 1.5, 2.5)
SL_BUF, TRAIL, SR_DIST, DBL_TOL, DBL_LIFE = 0.15, 2.0, 1.0, 0.3, 30

NEW_TRADE = dict(pos=0, entry=0.0, sl=0.0, risk=0.0, tp1=0.0, tp2=0.0, tp3=0.0, hits=0,
                 banked=0.0, entry_time=0, armed=0, arm_time=0, re_used=False, last_sig=0,
                 trades=0, wins=0, net_r=0.0, last_time=0)


def get_cost(symbol):
    return COSTS.get(symbol, COSTS.get("default", 0.0))


def is_crypto(symbol):
    return symbol.split("/")[0] in {"BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "LTC"}


def market_closed(now):
    """Forex and gold weekend: Friday 17:00 to Sunday 17:00 New York."""
    ny = now.tz_convert("America/New_York")
    return ((ny.weekday() == 4 and ny.hour >= 17) or ny.weekday() == 5
            or (ny.weekday() == 6 and ny.hour < 17))


# ---------- data ----------
def fetch_twelvedata(symbol, interval):
    try:
        r = requests.get("https://twelvedata.com", timeout=30, params=dict(
            symbol=symbol, interval=interval, outputsize=5000, order="ASC",
            timezone="UTC", apikey=os.environ["TWELVEDATA_API_KEY"]))
        data = r.json()
    except requests.RequestException:
        raise RuntimeError(f"Could not reach Twelve Data for {symbol}") from None
    if "values" not in data:
        raise RuntimeError(f"Data error for {symbol}: {data.get('message', r.status_code)}")
    df = pd.DataFrame(data["values"])
    df.index = pd.to_datetime(df.pop("datetime"), utc=True)
    if "volume" not in df:
        df["volume"] = 0
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def fetch_kraken(symbol, interval):
    pair = "XBTUSD" if symbol == "BTC/USD" else symbol.replace("/", "")
    mins = 5 if interval == "5min" else 15
    try:
        r = requests.get("https://kraken.com", timeout=30,
                         params={"pair": pair, "interval": mins})
        data = r.json()
    except requests.RequestException:
        raise RuntimeError(f"Could not reach Kraken for {symbol}") from None
    if data.get("error"):
        raise RuntimeError(f"Kraken error for {symbol}: {data['error']}")
    result_key = [k for k in data["result"] if k != "last"][0]
    rows = data["result"][result_key]
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close", "vwap", "volume", "count"])
    df.index = pd.to_datetime(df["time"], unit="s", utc=True)
    return df[["open", "high", "low", "close", "volume"]].astype(float)


def fetch_yfinance(symbol, interval):
    yf_sym = symbol.replace("/", "-") if is_crypto(symbol) else symbol.replace("/", "") + "=X"
    yf_int = "5m" if interval == "5min" else "15m"
    try:
        df = yf.download(yf_sym, period="30d", interval=yf_int, progress=False, auto_adjust=False)
    except Exception as e:
        raise RuntimeError(f"Yahoo Finance error for {symbol}: {e}") from None
    if df is None or df.empty:
        raise RuntimeError(f"No data returned from Yahoo Finance for {symbol} ({yf_sym})")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df.index = pd.to_datetime(df.index, utc=True)
    if "volume" not in df:
        df["volume"] = 0
    return df[["open", "high", "low", "close", "volume"]].dropna().astype(float)


def fetch(symbol, interval):
    if symbol == "XAU/USD":
        return fetch_twelvedata(symbol, interval)
    if is_crypto(symbol):
        return fetch_kraken(symbol, interval)
    return fetch_yfinance(symbol, interval)


# ---------- indicators ----------
def rma(x, n):
    out = np.full(len(x), np.nan)
    valid = np.flatnonzero(~np.isnan(x))
    if len(valid) < n:
        return out
    start = valid[0] + n - 1
    out[start] = np.mean(x[valid[0]:start + 1])
    for i in range(start + 1, len(x)):
        out[i] = (out[i - 1] * (n - 1) + x[i]) / n
    return out


def ema(x, n):
    return pd.Series(x).ewm(span=n, adjust=False).mean().to_numpy()


def true_range(h, l, c):
    pc = np.r_[c[0], c[:-1]]
    return np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])


def trail(df, mult, length=10):
    h, l, c = (df[k].to_numpy() for k in ("high", "low", "close"))
    atr = rma(true_range(h, l, c), length)
    line = np.full(len(c), np.nan)
    direction = np.ones(len(c), dtype=int)
    up = dn = np.nan
    d = 1
    for i in range(len(c)):
        u = (h[i] + l[i]) / 2 - mult * atr[i]
        v = (h[i] + l[i]) / 2 + mult * atr[i]
        if i and c[i - 1] > up:
            u = max(u, up)
        if i and c[i - 1] < dn:
            v = min(v, dn)
        if d == 1 and c[i] < u:
            d = -1
        elif d == -1 and c[i] > v:
            d = 1
        up, dn = u, v
        line[i] = u if d == 1 else v
        direction[i] = d
    return line, direction


def higher_tf_dir(df, rule, mult, crypto):
    """Trend direction of the last COMPLETED higher timeframe candle."""
    if crypto:
        key = df.index.tz_localize(None).floor(rule)
    else:  # forex and gold days start at 17:00 New York
        local = df.index.tz_convert("America/New_York").tz_localize(None)
        key = (local - pd.Timedelta(hours=17)).floor(rule)
    htf = df.groupby(key).agg({"high": "max", "low": "min", "close": "last"})
    _, d = trail(htf, mult)
    prev = pd.Series(d, index=htf.index).shift(1)
    return prev.reindex(key).fillna(0).to_numpy().astype(int)


def pivots(x, n, high=True):
    """Value is reported n bars after the pivot, like ta.pivothigh / ta.pivotlow."""
    out = np.full(len(x), np.nan)
    y = x if high else -x
    for i in range(2 * n, len(y)):
        c = i - n
        if y[c] >= y[c - n:c].max() and y[c] > y[c + 1:i + 1].max():
            out[i] = x[c]
    return out


def analyse(df, p, crypto):
    o, h, l, c, v = (df[k].to_numpy() for k in ("open", "high", "low", "close", "volume"))
    n = len(c)
    tr = true_range(h, l, c)
    atr = rma(tr, 14)
    e50 = ema(c, 50)

    up = np.r_[0, np.diff(h)]
    down = np.r_[0, -np.diff(l)]
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    plus = 100 * rma(plus_dm, 14) / atr
    minus = 100 * rma(minus_dm, 14) / atr
    total = plus + minus
    adx = 100 * rma(np.abs(plus - minus) / np.where(total == 0, 1, total), 14)

    tline, tdir = trail(df, p["mult"])
    hdir = higher_tf_dir(df, p["htf"], p["mult"], crypto)
    lockdir = higher_tf_dir(df, p["lock"], p["mult"], crypto)

    rng = np.where(h > l, h - l, 1)
    clv = np.where(h > l, ((c - l) - (h - c)) / rng, 0.0)
    delta = ema(clv * np.where(v > 0, v, 1.0), 5)
    vavg = pd.Series(v).rolling(20).mean().to_numpy()
    vol_ok = (vavg > 0) & (v > vavg)
    has_volume = v[-100:].sum() > 0

    sph, spl = pivots(h, 5), pivots(l, 5, False)
    mph, mpl = pivots(h, 3), pivots(l, 3, False)
    srh, srl = pivots(h, 10), pivots(l, 10, False)

    res = {k: np.zeros(n, dtype=bool) for k in ("sweep_h", "sweep_l", "room_up", "room_dn", "dbl_top", "dbl_bot")}
    ms = np.zeros(n, dtype=int)
    sweep_highs, sweep_lows, resist, support = [], [], [], []
    last_ph = last_pl = prev_h = prev_l = np.nan
    top_bar = bot_bar = -10**9
    trend = 0

    for i in range(n):
        for levels, upper, piv, key in ((sweep_highs, True, sph, "sweep_h"), (sweep_lows, False, spl, "sweep_l")):
            for j in range(len(levels) - 1, -1, -1):
                lv = levels[j]
                if (h[i] > lv) if upper else (l[i] < lv):
                    levels.pop(j)
                    if (o[i] <= lv and c[i] < lv) if upper else (o[i] >= lv and c[i] > lv):
                        res[key][i] = True
            if not np.isnan(piv[i]):
                levels.append(piv[i])
                del levels[:-50]
        if not np.isnan(mph[i]):
            last_ph = mph[i]
        if not np.isnan(mpl[i]):
            last_pl = mpl[i]
        if c[i] > last_ph:
            trend, last_ph = 1, np.nan
        if c[i] < last_pl:
            trend, last_pl = -1, np.nan
        ms[i] = trend
        if not np.isnan(sph[i]):
            if abs(sph[i] - prev_h) <= DBL_TOL * atr[i]:
                top_bar = i
            prev_h = sph[i]
        if not np.isnan(spl[i]):
            if abs(spl[i] - prev_l) <= DBL_TOL * atr[i]:
                bot_bar = i
            prev_l = spl[i]
        res["dbl_top"][i] = i - top_bar <= DBL_LIFE
        res["dbl_bot"][i] = i - bot_bar <= DBL_LIFE
        for levels, upper, piv, key in ((resist, True, srh, "room_up"), (support, False, srl, "room_dn")):
            clear = True
            for j in range(len(levels) - 1, -1, -1):
                lv = levels[j]
                if (c[i] > lv) if upper else (c[i] < lv):
                    levels.pop(j)
                elif abs(lv - c[i]) < SR_DIST * atr[i]:

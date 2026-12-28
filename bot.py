"""Wizee610 15M cloud bot: port of Confluence Trend v3, Telegram signals & journal."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ---------- settings ----------
SYMBOLS = [s.strip() for s in os.getenv("SYMBOLS", "XAU/USD").split(",") if s.strip()]
MODE = os.getenv("MODE", "Both")
BALANCE = float(os.getenv("BALANCE", "700"))
RISK_PCT = float(os.getenv("RISK_PCT", "2.0"))
STATE_FILE = Path("state.json")
JOURNAL_FILE = Path("journal.csv")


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

# 15M optimized v3 parameters
TAG, BAR_SEC, MIN_SCORE, ATR_MULT, COOLDOWN, HTF_RULE = "15M", 900, 4, 4.0, 8, "240min"
ADX_MIN, MAX_DIST, HUGE_MULT, MAX_RISK, MIN_RISK = 22.0, 2.5, 2.0, 3.5, 1.0
RR = (1.0, 2.0, 3.0)
SL_BUF, TRAIL_MULT, SR_DIST, DBL_TOL, DBL_LIFE = 0.25, 2.0, 1.0, 0.3, 30
ONE_PER = False

NEW_TRADE = dict(pos=0, entry=0.0, sl=0.0, risk=0.0, tp1=0.0, tp2=0.0, tp3=0.0, hits=0,
                 banked=0.0, entry_time=0, last_sig=0, trades=0, wins=0, net_r=0.0, last_time=0)


def get_cost(symbol):
    return COSTS.get(symbol, COSTS.get("default", 0.0))


def is_crypto(symbol):
    return symbol.split("/")[0] in {"BTC", "ETH", "SOL", "XRP", "BNB", "DOGE", "ADA", "LTC"}


def market_closed(now):
    ny = now.tz_convert("America/New_York")
    return ((ny.weekday() == 4 and ny.hour >= 17) or ny.weekday() == 5
            or (ny.weekday() == 6 and ny.hour < 17))


# ---------- data ----------
def fetch_twelvedata(symbol):
    url = "https://api." + "twelvedata" + ".com/time_series"
    try:
        r = requests.get(url, timeout=30, params=dict(
            symbol=symbol, interval="15min", outputsize=5000, order="ASC",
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


def fetch_kraken(symbol):
    pair = "XBTUSD" if symbol == "BTC/USD" else symbol.replace("/", "")
    url = "https://api." + "kraken" + ".com/0/public/OHLC"
    try:
        r = requests.get(url, timeout=30, params={"pair": pair, "interval": 15})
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


def fetch_yfinance(symbol):
    yf_sym = symbol.replace("/", "-") if is_crypto(symbol) else symbol.replace("/", "") + "=X"
    try:
        df = yf.download(yf_sym, period="30d", interval="15m", progress=False, auto_adjust=False)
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


def fetch(symbol):
    if symbol == "XAU/USD":
        return fetch_twelvedata(symbol)
    if is_crypto(symbol):
        return fetch_kraken(symbol)
    return fetch_yfinance(symbol)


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


def trail(df, mult=ATR_MULT, length=10):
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
    if crypto:
        key = df.index.tz_localize(None).floor(rule)
    else:
        local = df.index.tz_convert("America/New_York").tz_localize(None)
        key = (local - pd.Timedelta(hours=17)).floor(rule)
    htf = df.groupby(key).agg({"high": "max", "low": "min", "close": "last"})
    _, d = trail(htf, mult)
    prev = pd.Series(d, index=htf.index).shift(1)
    return prev.reindex(key).fillna(0).to_numpy().astype(int)


def pivots(x, n, high=True):
    out = np.full(len(x), np.nan)
    y = x if high else -x
    for i in range(2 * n, len(y)):
        c = i - n
        if y[c] >= y[c - n:c].max() and y[c] > y[c + 1:i + 1].max():
            out[i] = x[c]
    return out


def analyse(df, crypto):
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

    tline, tdir = trail(df, ATR_MULT)
    hdir = higher_tf_dir(df, HTF_RULE, ATR_MULT, crypto)

    rng = np.where(h > l, h - l, 1)
    clv = np.where(h > l, ((c - l) - (h - c)) / rng, 0.0)
    delta = ema(clv * np.where(v > 0, v, 1.0), 5)
    vavg = pd.Series(v).rolling(20).mean().to_numpy()
    vol_ok = (vavg > 0) & (v > vavg)
    has_volume = v[-100:].sum() > 0

    sph, spl = pivots(h, 8), pivots(l, 8, False)
    mph, mpl = pivots(h, 5), pivots(l, 5, False)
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
                    clear = False
            if not np.isnan(piv[i]):
                levels.append(piv[i])
                del levels[:-30]
            res[key][i] = clear

    times = (df.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    hour = df.index.tz_convert("Africa/Lagos").hour
    res.update(o=o, h=h, l=l, c=c, atr=atr, e50=e50, adx=adx, tline=tline, tdir=tdir, hdir=hdir,
               delta=delta, vol_ok=vol_ok, has_volume=has_volume, ms=ms,
               time=times.to_numpy(), in_sess=np.asarray((hour >= 8) & (hour < 20)))
    return res

# ---------- trade engine & journal ----------
def fmt(x, symbol):
    digits = 2 if x > 500 else 3 if x > 20 else 5
    return f"{x:.{digits}f}"


def lot_text(symbol, entry, risk):
    base, quote = symbol.split("/")
    fx = 1.0 if quote == "USD" else (1.0 / entry if base == "USD" else None)
    if fx is None and quote == "JPY":
        try:
            jpy = yf.Ticker("USDJPY=X").fast_info.get("lastPrice")
            if jpy:
                fx = 1.0 / float(jpy)
        except Exception:
            pass
    if fx is None:
        return "calculate manually"
    contract = 100.0 if base == "XAU" else 1.0 if is_crypto(symbol) else 100000.0
    lots = np.floor(BALANCE * RISK_PCT / 100 / (risk * contract * fx) * 100) / 100
    return "Below 0.01, skip" if lots < 0.01 else f"{lots:.2f}"


def log_journal(symbol, pos, entry, exit_px, net_r, reason):
    is_new = not JOURNAL_FILE.exists()
    pnl_usd = round(net_r * BALANCE * RISK_PCT / 100.0, 2)
    now_lagos = pd.Timestamp.now(tz="Africa/Lagos").strftime("%Y-%m-%d %H:%M")
    with JOURNAL_FILE.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["closed_lagos", "symbol", "tf", "side", "entry", "exit", "net_r", "pnl_usd", "result", "reason"])
        w.writerow([now_lagos, symbol, TAG, "BUY" if pos == 1 else "SELL",
                    fmt(entry, symbol), fmt(exit_px, symbol), round(net_r, 2), pnl_usd,
                    "WIN" if net_r > 0 else "LOSS", reason])
    return pnl_usd


def close_trade(s, price, symbol, reason=""):
    cost = get_cost(symbol)
    result = s["banked"] + (1 - s["hits"] / 3) * s["pos"] * (price - s["entry"]) / s["risk"] - cost / s["risk"]
    pnl_usd = log_journal(symbol, s["pos"], s["entry"], price, result, reason)
    s["net_r"] += result
    s["trades"] += 1
    s["wins"] += int(result > 0)
    s["pos"] = 0
    return result, pnl_usd


def step(s, a, i, symbol):
    ev = []
    t, h, l, c, atr = int(a["time"][i]), a["h"][i], a["l"][i], a["c"][i], a["atr"][i]
    tdir = int(a["tdir"][i])
    changed = tdir != a["tdir"][i - 1]
    crypto = is_crypto(symbol)

    if s["pos"] and t > s["entry_time"]:
        pos = s["pos"]
        if (l <= s["sl"]) if pos == 1 else (h >= s["sl"]):
            reason = "Protected SL" if s["hits"] else "Stop Loss"
            res_r, pnl = close_trade(s, s["sl"], symbol, reason)
            ev.append(f"{'🛡 Protected stop hit' if s['hits'] else '❌ Stop loss hit'} ({res_r:+.2f}R | ${pnl:+.2f})")
        else:
            best = h if pos == 1 else l
            if s["hits"] == 0 and pos * (best - s["tp1"]) >= 0:
                s["hits"], s["banked"] = 1, s["banked"] + RR[0] / 3
                s["sl"] = s["entry"]
                ev.append("✅ TP1 hit. Close 1/3 and move SL to entry")
            if s["hits"] == 1 and pos * (best - s["tp2"]) >= 0:
                s["hits"], s["banked"] = 2, s["banked"] + RR[1] / 3
                ev.append("✅ TP2 hit. Close another 1/3")
            if s["hits"] == 2 and pos * (best - s["tp3"]) >= 0:
                s["banked"] += RR[2] / 3
                result = s["banked"] - get_cost(symbol) / s["risk"]
                pnl = log_journal(symbol, pos, s["entry"], s["tp3"], result, "TP3 Hit")
                s["net_r"] += result
                s["trades"] += 1
                s["wins"] += int(result > 0)
                s["pos"], s["hits"] = 0, 3
                ev.append(f"🏆 TP3 hit. Close the rest ({result:+.2f}R | ${pnl:+.2f})")

    if s["pos"] and s["hits"] >= 2:
        pos = s["pos"]
        cand = c - pos * TRAIL_MULT * atr
        cand = min(max(cand, s["tp1"]), c) if pos == 1 else max(min(cand, s["tp1"]), c)
        new_sl = max(s["sl"], cand) if pos == 1 else min(s["sl"], cand)
        if fmt(new_sl, symbol) != fmt(s["sl"], symbol):
            ev.append(f"📈 Move SL to {fmt(new_sl, symbol)}")
        s["sl"] = float(new_sl)

    if s["last_sig"] and changed and tdir == -s["last_sig"]:
        s["last_sig"] = 0

    gap = not crypto and t - a["time"][i - 1] > BAR_SEC + 1800
    since = int(np.sum((a["time"][:i + 1] > s["entry_time"]))) if s["entry_time"] else 10**9
    has_vol = a["has_volume"]
    min_sc = MIN_SCORE if has_vol else MIN_SCORE - 1

    score_l = sum(map(bool, (a["hdir"][i] == 1, a["ms"][i] == 1, c > a["e50"][i], a["delta"][i] > 0,
                             a["vol_ok"][i], a["dbl_bot"][i])))
    score_s = sum(map(bool, (a["hdir"][i] == -1, a["ms"][i] == -1, c < a["e50"][i], a["delta"][i] < 0,
                             a["vol_ok"][i], a["dbl_top"][i])))

    cd_ok = since > COOLDOWN or max(score_l, score_s) >= 5
    ready = (a["adx"][i] >= ADX_MIN and abs(c - a["e50"][i]) <= MAX_DIST * atr
             and h - l <= a["atr"][i - 1] * HUGE_MULT and (crypto or a["in_sess"][i])
             and not gap and i > 50 and cd_ok)

    allow_l = a["room_up"][i] and a["hdir"][i] == 1
    allow_s = a["room_dn"][i] and a["hdir"][i] == -1

    use_flip, use_sweep = MODE != "Liquidity sweep", MODE != "Trend flip"
    flip_l = tdir == 1 and a["tdir"][i - 1] == -1
    flip_s = tdir == -1 and a["tdir"][i - 1] == 1
    raw_l = (use_flip and (tdir == 1 if ONE_PER else flip_l)) or (use_sweep and a["sweep_l"][i])
    raw_s = (use_flip and (tdir == -1 if ONE_PER else flip_s)) or (use_sweep and a["sweep_h"][i])

    sig_l = ready and raw_l and not raw_s and score_l >= min_sc and allow_l and (not ONE_PER or s["last_sig"] != 1)
    sig_s = ready and raw_s and not raw_l and score_s >= min_sc and allow_s and (not ONE_PER or s["last_sig"] != -1)

    want = 1 if sig_l else -1 if sig_s else 0
    if not want:
        return ev

    stop_ref = a["tline"][i]
    if use_sweep and want == 1 and a["sweep_l"][i]:
        stop_ref = l - SL_BUF * atr
    if use_sweep and want == -1 and a["sweep_h"][i]:
        stop_ref = h + SL_BUF * atr
    if want * (c - stop_ref) > MAX_RISK * atr or want == s["pos"]:
        return ev

    if s["pos"]:
        res_r, pnl = close_trade(s, c, symbol, "Opposite Signal")
        ev.append(f"🔄 Opposite signal. Trade closed ({res_r:+.2f}R | ${pnl:+.2f})")

    risk = float(max(want * (c - stop_ref), MIN_RISK * atr))
    s.update(pos=want, entry=float(c), risk=risk, sl=float(c - want * risk), hits=0, banked=0.0,
             tp1=float(c + want * risk * RR[0]), tp2=float(c + want * risk * RR[1]),
             tp3=float(c + want * risk * RR[2]), entry_time=t, last_sig=want)

    side = "🟢 BUY" if want == 1 else "🔴 SELL"
    score = score_l if want == 1 else score_s
    ev.append("\n".join([
        f"{side}  Score {score}/{6 if has_vol else 5}",
        f"Entry: {fmt(c, symbol)}",
        f"SL: {fmt(s['sl'], symbol)}",
        f"TP1: {fmt(s['tp1'], symbol)}",
        f"TP2: {fmt(s['tp2'], symbol)}",
        f"TP3: {fmt(s['tp3'], symbol)}",
        f"Lot size: {lot_text(symbol, c, risk)}",
    ]))
    return ev


def run(df, state, symbol, now):
    df = df[df.index + pd.Timedelta(seconds=BAR_SEC) <= now]
    if len(df) < 300:
        raise RuntimeError(f"Not enough candles for {symbol} {TAG}: {len(df)}")
    a = analyse(df, is_crypto(symbol))
    first = state is None
    s = dict(NEW_TRADE, **(state or {}))
    start = 60 if first else int(np.searchsorted(a["time"], s["last_time"], side="right"))
    messages = []
    for i in range(max(start, 1), len(df)):
        ev = step(s, a, i, symbol)
        s["last_time"] = int(a["time"][i])
        if ev and not first:
            closed = pd.Timestamp(int(a["time"][i]) + BAR_SEC, unit="s", tz="UTC")
            head = f"⏱ [{TAG}] {symbol}\nCandle closed {closed.tz_convert('Africa/Lagos'):%d %b %H:%M} Lagos"
            if now - closed > pd.Timedelta(seconds=2 * BAR_SEC):
                head += "\n⚠️ LATE ALERT. Do not chase the entry"
            messages.append(head + "\n" + "\n".join(ev))
    if first:
        s.update(pos=0, trades=0, wins=0, net_r=0.0)
        messages.append(f"✅ Wizee610 bot is watching [{TAG}] {symbol}")
    return messages, s


# ---------- telegram & state ----------
def send(text):
    token, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    url = "https://api." + "telegram" + f".org/bot{token}/sendMessage"
    try:
        r = requests.post(url, timeout=30, json={"chat_id": chat, "text": text})
    except requests.RequestException:
        raise RuntimeError("Could not reach Telegram") from None
    if not r.ok:
        raise RuntimeError(f"Telegram error {r.status_code}: {r.json().get('description')}")


def handle_commands_and_recaps(states):
    meta = states.setdefault("_meta", {"update_id": 0, "last_daily": "", "last_weekly": ""})
    token, chat = os.environ["TELEGRAM_BOT_TOKEN"], str(os.environ["TELEGRAM_CHAT_ID"])
    base_url = "https://api." + "telegram" + f".org/bot{token}"

    try:
        r = requests.get(f"{base_url}/getUpdates", timeout=15,
                         params={"offset": meta["update_id"] + 1, "timeout": 1}).json()
        for upd in r.get("result", []):
            meta["update_id"] = max(meta["update_id"], upd["update_id"])
            msg = upd.get("message") or upd.get("channel_post") or {}
            if str(msg.get("chat", {}).get("id")) != chat:
                continue
            txt = (msg.get("text") or "").strip().lower()
            if txt.startswith("/stats"):
                feeds = [v for k, v in states.items() if k != "_meta" and isinstance(v, dict)]
                trades = sum(v.get("trades", 0) for v in feeds)
                wins = sum(v.get("wins", 0) for v in feeds)
                net_r = sum(v.get("net_r", 0.0) for v in feeds)
                wr = (wins / trades * 100) if trades else 0.0
                est_bal = BALANCE + net_r * BALANCE * RISK_PCT / 100.0
                send(f"📊 Wizee610 15M Live Stats\nTrades: {trades} ({wins}W / {trades - wins}L)\n"
                     f"Win Rate: {wr:.1f}%\nNet R: {net_r:+.2f}R\nEst. Balance: ${est_bal:.2f}")
            elif txt.startswith("/open"):

            elif txt.startswith("/open"):
                active = [f"• {k} {'BUY' if v['pos'] == 1 else 'SELL'} @ {v['entry']}"
                          for k, v in states.items() if k != "_meta" and isinstance(v, dict) and v.get("pos")]
                send("📌 Open Positions:\n" + ("\n".join(active) if active else "None right now."))
    except Exception:
        pass

    lagos = pd.Timestamp.now(tz="Africa/Lagos")
    today_str = lagos.strftime("%Y-%m-%d")
    if lagos.hour == 20 and meta.get("last_daily") != today_str and JOURNAL_FILE.exists():
        meta["last_daily"] = today_str
        df_j = pd.read_csv(JOURNAL_FILE)
        day_df = df_j[df_j["closed_lagos"].str.startswith(today_str)]
        if not day_df.empty:
            w = int((day_df["net_r"] > 0).sum())
            send(f"📅 Daily Journal Recap ({today_str})\nClosed: {len(day_df)} ({w}W / {len(day_df) - w}L)\n"
                 f"Net R: {day_df['net_r'].sum():+.2f}R | P&L: ${day_df['pnl_usd'].sum():+.2f}")
        if lagos.weekday() == 4 and meta.get("last_weekly") != today_str:
            meta["last_weekly"] = today_str
            week_df = df_j.tail(50)
            w = int((week_df["net_r"] > 0).sum())
            send(f"🗓 Weekly Recap\nRecent Closed: {len(week_df)} ({w}W / {len(week_df) - w}L)\n"
                 f"Net R: {week_df['net_r'].sum():+.2f}R | P&L: ${week_df['pnl_usd'].sum():+.2f}")


def main():
    if os.getenv("SEND_TEST") == "true":
        send("Test from your Wizee610 15M bot. Telegram is connected.")
    states = json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
    failed = False
    for symbol in SYMBOLS:
        now = pd.Timestamp.now(tz="UTC")
        old = states.get(symbol)
        if old and now.timestamp() < old["last_time"] + 2 * BAR_SEC:
            continue
        if old and not is_crypto(symbol) and market_closed(now - pd.Timedelta(minutes=30)):
            continue
        try:
            messages, new = run(fetch(symbol), old, symbol, now)
            for m in messages[-10:]:
                send(m)
            states[symbol] = new
            STATE_FILE.write_text(json.dumps(states, indent=1))
            print(f"{symbol} [15M]: ok, {len(messages)} message(s)")
        except Exception as err:
            failed = True
            print(f"{symbol} [15M]: {type(err).__name__}: {err}")
    handle_commands_and_recaps(states)
    STATE_FILE.write_text(json.dumps(states, indent=1))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

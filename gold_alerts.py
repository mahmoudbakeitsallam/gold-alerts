# -*- coding: utf-8 -*-
"""
Gold M30 signals -> Telegram  (alerts only, no trades)  -  strategy v2 ("HERO + F")
====================================================================================
Data   : Yahoo gold futures "GC=F", 5-minute bars, built into 30-minute candles.
Session: 18:00 -> 17:00 New York. Everything is closed 30 min before the end (16:30 NY).
Levels : previous session VAH / VAL / POC (70%), today's VWAP (hl2 x volume, from 18:00 NY),
         yesterday's VWAP close.
The bot follows ONE virtual position (like an EA) and sends: entry, flip, partial, stop,
break-even and session close - each in a clean, structured message.

Rules (decided on CLOSED 30m candles; only the close price counts, never a wick):
 1) Value Area width
    - wide  (VAH-VAL > 30$): entries by the two VWAPs - close above both = BUY, below both = SELL.
      Max 3 entries a day (4 after a sideways day: yesterday's range < 60% of the 14-day average).
    - narrow (<= 30$): no two-VWAP entries - wait for a VAH / VAL break.
 2) Flips on VAH / VAL: max 4 a day. If today's VWAP is within 5$ of the line, the close must be
    beyond the line AND beyond VWAP; otherwise a close beyond the line is enough.
 3) Extension day (today's VWAP >= 2x the 20-day average away from yesterday's VWAP): today's
    VWAP only. The first reversal against the move needs a 30$+ move from the session open first.
 4) Extension day ladder - max 4 VWAP trades a session, each one harder:
    trade 1-2: 1 close beyond VWAP | trade 3: 2 closes in a row | trade 4: 2 closes, the 2nd 5$+
    beyond VWAP. Then no more entries that day.
 5) A trade that has made 30$+ is flipped against only on 2 closes in a row beyond the line, or on
    a close beyond the last swing (high for a sell / low for a buy) before the pullback.
 6) Partials like V49F: sweep flip -> 50% at the opposite VA line; extension reversal -> 50% at the
    nearest level ahead (yesterday's VWAP / VAH / VAL); with the extension -> 50% at +40$.
    Then stop to entry. Two-VWAP entries and VA breaks are held whole.
 Stop 25$ on every trade.

Run:
  python gold_alerts.py                 check and send new signals
  python gold_alerts.py --no-telegram   print only
  python gold_alerts.py --replay N      print the signals of the last N sessions (test)
  python gold_alerts.py --test-telegram send a test message
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import requests

# =============================== SETTINGS ===================================
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")   # empty = found automatically (channel / chat)

SYMBOL = "GC=F"            # Yahoo gold futures (prices are a few $ away from spot XAUUSD)
SPOT_SYMBOL = "XAUUSD=X"   # Yahoo spot gold - prices shown in messages = spot (like MT5)
SYMBOL_NAME = "XAUUSD"
BAR_MINUTES = 30
VALUE_AREA_PCT = 0.70
PROFILE_STEP = 0.5         # $ per price bin for the volume profile

STOP_USD = 25.0            # stop on every trade
NARROW_VA_USD = 30.0       # rule 1: narrow Value Area
MAX_2VWAP_NORMAL = 3       # rule 1: two-VWAP entries a day
MAX_2VWAP_SIDEWAYS = 4     #         ... after a sideways day
SIDEWAYS_PCT = 60.0        #         sideways day = yesterday's range < this % of the average
ADR_DAYS = 14
MAX_VA_FLIPS = 4           # rule 2
VWAP_NEAR_LINE_USD = 5.0   # rule 2
EXT_MULT = 2.0             # rule 3: extension = VWAP distance >= 2x average ...
EXT_LOOKBACK = 20          #         ... of the last 20 sessions
FIRST_REV_MOVE_USD = 30.0  # rule 3
MAX_VWAP_TRADES = 4        # rule 4
LADDER_STRONG_USD = 5.0    # rule 4: trade 4, 2nd close this far beyond VWAP
PROTECT_PROFIT_USD = 30.0  # rule 5
SWING_BARS = 2             # rule 5: swing high / low = higher / lower than this many bars each side
PARTIAL_PCT = 50           # rule 6
TREND_PARTIAL_USD = 40.0   # rule 6
CLOSE_BEFORE_MIN = 30      # close everything 30 min before 17:00 NY
SKIP_FIRST_BAR = True      # no entry on the first 30m bar of the session (VWAP not formed)
MAX_ALERT_AGE_MIN = 20     # never send alerts older than this (first run / long delays)

STATE_FILE = "gold_alerts_state.json"
NY = "America/New_York"
# ============================================================================


# ---------------------------------------------------------------- data
def _yf(sym):
    import yfinance as yf
    try:
        df = yf.download(sym, period="45d", interval="5m", auto_adjust=False, progress=False)
    except Exception as ex:
        print(f"download {sym} failed: {ex}")
        return None
    if df is None or not len(df):
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().astype(float)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.tz_convert(NY)


def download():
    """Futures volume + SPOT prices (so the levels match XAUUSD on MT5 / TradingView).
    Spot prices come from SPOT_SYMBOL; where a spot bar is missing, futures price minus the
    futures-spot gap (basis) is used. If spot data fails, futures minus the last known gap."""
    fut = _yf(SYMBOL)
    if fut is None:
        sys.exit("No data from Yahoo")
    spot = _yf(SPOT_SYMBOL)
    if spot is None or len(spot) < 100:
        print("spot data not available - using futures prices")
        return fut
    j = fut.join(spot[["Open", "High", "Low", "Close"]], rsuffix="_s", how="left")
    basis = (j["Close"] - j["Close_s"])
    basis = basis.where(basis.abs() < 150).rolling(12, min_periods=1).median().ffill().bfill()
    out = fut.copy()
    for c in ("Open", "High", "Low", "Close"):
        out[c] = j[c + "_s"].where(j[c + "_s"].notna(), j[c] - basis)
    out["High"] = out[["Open", "High", "Close"]].max(axis=1)
    out["Low"] = out[["Open", "Low", "Close"]].min(axis=1)
    print(f"spot prices on · futures-spot gap now {basis.iloc[-1]:.2f}$ · spot bars {j['Close_s'].notna().mean():.0%}")
    return out


def session_id(idx):
    """Trading day: 18:00 NY starts the next day's session."""
    return (idx + pd.Timedelta(hours=6)).date


def to_bars(df5):
    rule = f"{BAR_MINUTES}min"
    b = df5.resample(rule, label="left", closed="left").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
    return b


# ---------------------------------------------------------------- levels
def value_area(df):
    """Volume profile of one session -> (VAL, VAH, POC). Each bar's volume is spread over its range."""
    lo, hi = df["Low"].min(), df["High"].max()
    nb = max(1, int(np.ceil((hi - lo) / PROFILE_STEP)) + 1)
    prof = np.zeros(nb)
    for l, h, v in zip(df["Low"].values, df["High"].values, df["Volume"].values):
        a = int((l - lo) // PROFILE_STEP)
        b = int((h - lo) // PROFILE_STEP)
        prof[a:b + 1] += v / (b - a + 1) if v > 0 else 1.0 / (b - a + 1)
    poc = int(np.argmax(prof))
    tot, acc = prof.sum(), prof[poc]
    i = j = poc
    while acc < VALUE_AREA_PCT * tot and (i > 0 or j < nb - 1):
        up = prof[j + 1] if j < nb - 1 else -1
        dn = prof[i - 1] if i > 0 else -1
        if up >= dn:
            j += 1
            acc += prof[j]
        else:
            i -= 1
            acc += prof[i]
    price = lambda k: lo + (k + 0.5) * PROFILE_STEP
    return price(i) - PROFILE_STEP / 2, price(j) + PROFILE_STEP / 2, price(poc)


def add_vwap(df):
    """Daily VWAP anchored at the session start (hl2 x volume)."""
    df = df.copy()
    hl2 = (df["High"] + df["Low"]) / 2
    vol = df["Volume"].where(df["Volume"] > 0, 1.0)
    g = df["sid"]
    df["VWAP"] = (hl2 * vol).groupby(g).cumsum() / vol.groupby(g).cumsum()
    return df


def build(df5):
    df5 = df5.copy()
    df5["sid"] = session_id(df5.index)
    sessions = sorted(df5["sid"].unique())
    lv = {}
    vw5 = add_vwap(df5)
    for k, s in enumerate(sessions):
        d = df5[df5["sid"] == s]
        val, vah, poc = value_area(d)
        lv[s] = {"VAL": val, "VAH": vah, "POC": poc, "H": d["High"].max(), "L": d["Low"].min(),
                 "VWAP_close": float(vw5[vw5["sid"] == s]["VWAP"].iloc[-1])}
    # 30-minute candles with the levels of the PREVIOUS session
    bars = to_bars(df5[["Open", "High", "Low", "Close", "Volume"]])
    bars["sid"] = session_id(bars.index)
    bars = add_vwap(bars)
    prev = {s: sessions[k - 1] for k, s in enumerate(sessions) if k > 0}
    # average VWAP move between sessions (for the extension test)
    closes = [lv[s]["VWAP_close"] for s in sessions]
    moves = [abs(closes[k] - closes[k - 1]) for k in range(1, len(closes))]
    avg_move = {}
    for k, s in enumerate(sessions):
        past = moves[max(0, k - 1 - EXT_LOOKBACK):max(0, k - 1)]
        avg_move[s] = float(np.mean(past)) if len(past) >= 5 else None
    return bars, lv, prev, avg_move


# ---------------------------------------------------------------- telegram
def load_state():
    try:
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(s):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=1)


def _updates():
    r = requests.get(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/getUpdates", timeout=20).json()
    return r.get("result", [])


def resolve_chat_id():
    """Where to send: TELEGRAM_CHAT_ID setting -> a Telegram CHANNEL the bot was added to as admin
    -> your private chat with the bot. Found ids are saved in the state file."""
    global TELEGRAM_CHAT_ID
    if TELEGRAM_CHAT_ID or not TELEGRAM_TOKEN:
        return TELEGRAM_CHAT_ID
    st = load_state()
    if st.get("_channel_id"):
        TELEGRAM_CHAT_ID = str(st["_channel_id"])
        return TELEGRAM_CHAT_ID
    try:
        ups = _updates()
        chans = []
        for u in ups:
            for k in ("channel_post", "my_chat_member", "edited_channel_post"):
                ch = (u.get(k) or {}).get("chat") or {}
                if ch.get("type") == "channel":
                    chans.append((ch["id"], ch.get("title", "")))
        if chans:
            cid, title = chans[-1]
            st["_channel_id"] = str(cid)
            save_state(st)
            TELEGRAM_CHAT_ID = str(cid)
            print(f"[telegram] channel found: {title} ({cid}) - alerts go to the channel")
            return TELEGRAM_CHAT_ID
        if st.get("_chat_id"):
            TELEGRAM_CHAT_ID = str(st["_chat_id"])
            return TELEGRAM_CHAT_ID
        ids = [u["message"]["chat"]["id"] for u in ups if "message" in u]
        if ids:
            TELEGRAM_CHAT_ID = str(ids[-1])
            st["_chat_id"] = TELEGRAM_CHAT_ID
            save_state(st)
            print("[telegram] chat id found:", TELEGRAM_CHAT_ID)
    except Exception as e:
        print("[telegram] could not read updates:", e)
        if st.get("_chat_id"):
            TELEGRAM_CHAT_ID = str(st["_chat_id"])
    if not TELEGRAM_CHAT_ID:
        print("[telegram] no chat id yet - send any message (e.g. /start) to your bot, then run again")
    return TELEGRAM_CHAT_ID


def tg_send(text):
    if not TELEGRAM_TOKEN or not resolve_chat_id():
        print("[telegram] token / chat id not set - message not sent")
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage",
                          data={"chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML"}, timeout=20)
        if r.status_code != 200:
            print("[telegram] error:", r.text[:200])
            return False
        return True
    except Exception as e:
        print("[telegram] error:", e)
        return False



# ---------------------------------------------------------------- the strategy (virtual position)
class Pos:
    def __init__(self, d, entry, rule, t):
        self.dir, self.entry, self.rule, self.t = d, entry, rule, t
        self.sl = entry - d * STOP_USD
        self.half = False                       # partial taken
        self.best = entry                       # best price reached (rule 5)
        self.target = None                      # partial target (rule 6)
        self.bar = 0                            # index of the entry bar in the session


SETUP = {
    "2V":   ("Above both VWAPs", "Below both VWAPs"),
    "BRK":  ("VAH Break", "VAL Break"),
    "SWP":  ("VAL Sweep (back above)", "VAH Sweep (back below)"),
    "PROT": ("Close above VAH (protection)", "Close below VAL (protection)"),
    "EXT":  ("VWAP Up (with the extension)", "VWAP Down (with the extension)"),
    "REV":  ("VWAP Reversal Up", "VWAP Reversal Down"),
}


def setup_name(rule, d):
    return SETUP[rule][0] if d > 0 else SETUP[rule][1]


def swing_beyond(b, i, pos):
    """rule 5: close beyond the last swing high (sell) / swing low (buy) before the pullback."""
    h, l, c = b["High"].values, b["Low"].values, b["Close"].values
    k = SWING_BARS
    for j in range(i - 1 - k, max(pos.bar, k) - 1, -1):
        if pos.dir < 0 and h[j] == max(h[j - k:j + k + 1]):
            return c[i] > h[j]
        if pos.dir > 0 and l[j] == min(l[j - k:j + k + 1]):
            return c[i] < l[j]
    return False


def closes_beyond(c, line, i, d, n, need_last=0.0):
    """n closes in a row (bars i-n+1 .. i) beyond the line in direction d; the last one >= need_last beyond."""
    if i - n + 1 < 0:
        return False
    for j in range(i - n + 1, i + 1):
        ln = line[j] if hasattr(line, "__len__") else line
        if not (c[j] > ln if d > 0 else c[j] < ln):
            return False
    ln = line[i] if hasattr(line, "__len__") else line
    return (c[i] - ln) * d >= need_last


def simulate_session(b30, b5, L, prev_vw, avg_move, sideways, now):
    """Replay one session like an EA would trade it. Returns a list of events."""
    ev = []
    if not len(b30) or not len(b5):
        return ev
    vah, val, poc = L["VAH"], L["VAL"], L["POC"]
    width = vah - val
    narrow = width <= NARROW_VA_USD
    max2v = MAX_2VWAP_SIDEWAYS if sideways else MAX_2VWAP_NORMAL
    c, vw = b30["Close"].values, b30["VWAP"].values
    day_open = float(b5["Open"].iloc[0])
    sess_end = b30.index[0].normalize() + pd.Timedelta(days=1, hours=17)          # 17:00 NY of the session day
    if b30.index[0].hour < 17:
        sess_end = b30.index[0].normalize() + pd.Timedelta(hours=17)
    cut = sess_end - pd.Timedelta(minutes=CLOSE_BEFORE_MIN)

    st = {"pos": None, "n2v": 0, "nflip": 0, "nvw": 0}
    zone = None
    ext = 0
    first_rev_done = False
    first_raw = 0
    day_hi = day_lo = day_open

    def add(kind, t, **kw):
        e = {"kind": kind, "t": t}
        e.update(kw)
        ev.append(e)

    def count_txt(rule):
        if rule == "2V":
            return f"Two-VWAP trade {st['n2v']}/{max2v}"
        if rule == "SWP":
            return f"VA flip {st['nflip']}/{MAX_VA_FLIPS}"
        if rule in ("EXT", "REV"):
            return f"VWAP trade {st['nvw']}/{MAX_VWAP_TRADES}"
        return ""

    def open_pos(d, rule, t, price, i, why, frm=None, pl_old=None, old_pid=None):
        p = Pos(d, price, rule, t)
        p.bar = i
        if rule == "SWP":
            line = vah if d > 0 else val
            p.target = line if (line - price) * d > 1.0 else None
        elif rule == "REV":
            cands = [x for x in (prev_vw, vah, val) if x and (x - price) * d > 1.0]
            p.target = (min(cands) if d > 0 else max(cands)) if cands else None
        elif rule == "EXT":
            p.target = price + d * TREND_PARTIAL_USD
        st["pos"] = p
        add("FLIP" if frm else "ENTRY", t, d=d, rule=rule, price=price, sl=p.sl, target=p.target,
            why=why, count=count_txt(rule), frm=frm, pl_old=pl_old, pid=str(t), old_pid=old_pid)

    def close_pos(t, price, why):
        p = st["pos"]
        add("EXIT", t, d=p.dir, price=price, entry=p.entry, pl=(price - p.entry) * p.dir, why=why, half=p.half,
            pid=str(p.t))
        st["pos"] = None

    def flip(d, rule, t, price, i, why):
        p = st["pos"]
        pl = (price - p.entry) * p.dir
        st["pos"] = None
        open_pos(d, rule, t, price, i, why, frm=p.dir, pl_old=pl, old_pid=str(p.t))
        ev[-1]["frm_half"] = p.half

    def profit_ok(p):
        return p is not None and (p.best - p.entry) * p.dir >= PROTECT_PROFIT_USD

    for i in range(len(b30)):
        t0 = b30.index[i]
        t_close = t0 + pd.Timedelta(minutes=BAR_MINUTES)
        if t_close > now:
            break
        # ---- inside the candle (5m): stop, partial, session close
        seg = b5[(b5.index >= t0) & (b5.index < t_close)]
        for t5, r in seg.iterrows():
            te = t5 + pd.Timedelta(minutes=5)
            day_hi, day_lo = max(day_hi, r["High"]), min(day_lo, r["Low"])
            p = st["pos"]
            if p is None:
                continue
            if t5 >= cut:
                close_pos(t5, float(r["Open"]), "Session close")
                continue
            hit_sl = (r["Low"] <= p.sl) if p.dir > 0 else (r["High"] >= p.sl)
            if hit_sl:
                close_pos(te, p.sl, "Break-even stop" if p.half else "Stop loss")
                continue
            p.best = max(p.best, r["High"]) if p.dir > 0 else min(p.best, r["Low"])
            if p.target and not p.half and ((r["High"] >= p.target) if p.dir > 0 else (r["Low"] <= p.target)):
                p.half = True
                p.sl = p.entry
                add("PARTIAL", te, d=p.dir, price=p.target, entry=p.entry, pl=abs(p.target - p.entry),
                    pid=str(p.t))
        if t_close > cut:
            continue
        ci, vi = c[i], vw[i]
        first = (i == 0)
        if first:
            add("PLAN", t_close, narrow=narrow, width=width, sideways=sideways, vah=vah, val=val, poc=poc,
                yvw=prev_vw, vw=vi, max2v=max2v)

        # ---- rule 3: extension day (latched for the rest of the session)
        if ext == 0 and avg_move and prev_vw and abs(vi - prev_vw) >= EXT_MULT * avg_move:
            ext = 1 if vi > prev_vw else -1
            add("EXTDAY", t_close, d=ext, dist=abs(vi - prev_vw), thr=EXT_MULT * avg_move, vw=vi, yvw=prev_vw)

        pos = st["pos"]
        # ================= extension day: today's VWAP only
        if ext != 0:
            side = 1 if ci > vi else (-1 if ci < vi else 0)
            if side == 0 or (pos and pos.dir == side) or st["nvw"] >= MAX_VWAP_TRADES:
                continue
            if first and SKIP_FIRST_BAR and pos is None:
                continue
            k = st["nvw"] + 1                              # rule 4: the ladder
            if k <= 2:
                ok = closes_beyond(c, vw, i, side, 1)
            elif k == 3:
                ok = closes_beyond(c, vw, i, side, 2)
            else:
                ok = closes_beyond(c, vw, i, side, 2, LADDER_STRONG_USD)
            if not ok:
                continue
            counter = (side != ext)
            if counter and not first_rev_done:            # rule 3: first reversal after a 30$ move
                moved = (day_hi - day_open) if ext > 0 else (day_open - day_lo)
                if moved < FIRST_REV_MOVE_USD:
                    continue
            if profit_ok(pos) and not (closes_beyond(c, vw, i, side, 2) or swing_beyond(b30, i, pos)):
                continue                                  # rule 5
            st["nvw"] += 1
            rule = "REV" if counter else "EXT"
            if counter:
                first_rev_done = True
            why = f"30m close {'above' if side > 0 else 'below'} today's VWAP ({vi:.2f})"
            if pos:
                flip(side, rule, t_close, ci, i, why)
            else:
                open_pos(side, rule, t_close, ci, i, why)
            continue

        # ================= normal day: Value Area lines (+ two VWAPs when the VA is wide)
        raw = 1 if ci > vah else (-1 if ci < val else 0)
        if first and SKIP_FIRST_BAR:
            first_raw = raw                               # read only - a break is not consumed
            continue
        if zone is None and first_raw and raw == 0:
            zone = first_raw                              # opened outside the VA, came back in = sweep
        sig, rule, line, why = 0, None, None, ""
        if zone is not None and raw != zone:
            if raw == 1:
                sig, rule, line, why = 1, "BRK", vah, f"30m close above VAH ({vah:.2f})"
            elif raw == -1:
                sig, rule, line, why = -1, "BRK", val, f"30m close below VAL ({val:.2f})"
            elif zone == 1:
                sig, rule, line, why = -1, "SWP", vah, f"30m close back below VAH ({vah:.2f})"
            else:
                sig, rule, line, why = 1, "SWP", val, f"30m close back above VAL ({val:.2f})"
            # rule 2: VWAP within 5$ of the line -> the close must also be beyond VWAP (else wait)
            if abs(vi - line) <= VWAP_NEAR_LINE_USD and not (ci > vi if sig > 0 else ci < vi):
                continue
            if abs(vi - line) <= VWAP_NEAR_LINE_USD:
                why += f" + beyond VWAP ({vi:.2f})"
        zone = raw

        if pos is not None:
            if sig == 0 or sig == pos.dir:
                continue
            protection = (rule == "BRK")                  # close beyond the opposite line: always
            if not protection and st["nflip"] >= MAX_VA_FLIPS:
                continue
            if profit_ok(pos) and not (closes_beyond(c, line, i, sig, 2) or swing_beyond(b30, i, pos)):
                continue                                  # rule 5
            if not protection:
                st["nflip"] += 1
            flip(sig, "PROT" if protection else rule, t_close, ci, i, why)
            continue

        # ---- flat
        if sig != 0 and rule == "SWP" and st["nflip"] < MAX_VA_FLIPS:   # VA sweep = entry on any day
            st["nflip"] += 1
            open_pos(sig, "SWP", t_close, ci, i, why)
            continue
        if narrow:                                        # rule 1: narrow VA -> wait for the break
            if sig != 0 and rule == "BRK":
                open_pos(sig, "BRK", t_close, ci, i, why)
            continue
        if st["n2v"] >= max2v or not prev_vw:            # rule 1: wide VA -> two-VWAP entries
            continue
        d = 1 if (ci > vi and ci > prev_vw) else (-1 if (ci < vi and ci < prev_vw) else 0)
        if d == 0:
            continue
        st["n2v"] += 1
        open_pos(d, "2V", t_close, ci, i,
                 f"30m close {'above' if d > 0 else 'below'} both VWAPs ({vi:.2f} / {prev_vw:.2f})")
    return ev


def all_events(df5, now=None):
    now = now or pd.Timestamp.now(tz=NY)
    bars, lv, prev, avg_move = build(df5)
    df5 = df5.copy()
    df5["sid"] = session_id(df5.index)
    sessions = sorted(lv)
    rng = {s: lv[s]["H"] - lv[s]["L"] for s in sessions}
    out = []
    for s in sessions:
        if s not in prev:
            continue
        p = prev[s]
        kp = sessions.index(p)
        past = [rng[x] for x in sessions[max(0, kp - ADR_DAYS):kp]]
        sideways = bool(past) and rng[p] < np.mean(past) * SIDEWAYS_PCT / 100.0
        b30 = bars[bars["sid"] == s]
        b5 = df5[df5["sid"] == s]
        for e in simulate_session(b30, b5, lv[p], lv[p]["VWAP_close"], avg_move.get(s), sideways, now):
            e["sid"] = str(s)
            out.append(e)
    return out


# ---------------------------------------------------------------- messages
LINE = "━━━━━━━━━━━━━━━━━━"


def _p(x):
    return f"{x:,.2f}"


def _t(t):
    return f"{t:%a %d %b · %H:%M} NY"


def _side(d):
    return "BUY" if d > 0 else "SELL"


def fmt(e):
    k = e["kind"]
    if k == "PLAN":
        va = "Narrow" if e["narrow"] else "Wide"
        plan = "Wait for a VAH / VAL break" if e["narrow"] else f"Two-VWAP entries (max {e['max2v']})"
        return "\n".join([
            f"📊 <b>{SYMBOL_NAME} · M30 · SESSION PLAN</b>", LINE,
            f"VAH      <code>{_p(e['vah'])}</code>",
            f"POC      <code>{_p(e['poc'])}</code>",
            f"VAL      <code>{_p(e['val'])}</code>",
            f"Width    <b>{e['width']:.1f}$ · {va}</b>",
            f"VWAP     <code>{_p(e['vw'])}</code>",
            f"Y-VWAP   <code>{_p(e['yvw'])}</code>", LINE,
            f"Day      {'After a sideways day' if e['sideways'] else 'Normal'}",
            f"Plan     {plan}",
            f"🕒 {_t(e['t'])}"])
    if k == "EXTDAY":
        return "\n".join([
            f"⚡ <b>{SYMBOL_NAME} · M30 · EXTENSION {'UP ⬆️' if e['d'] > 0 else 'DOWN ⬇️'}</b>", LINE,
            f"VWAP     <code>{_p(e['vw'])}</code>",
            f"Y-VWAP   <code>{_p(e['yvw'])}</code>",
            f"Gap      <b>{e['dist']:.1f}$</b>  (trigger {e['thr']:.1f}$)", LINE,
            f"Plan     Today's VWAP only · max {MAX_VWAP_TRADES} trades",
            f"🕒 {_t(e['t'])}"])
    if k in ("ENTRY", "FLIP"):
        d = e["d"]
        if k == "ENTRY":
            head = f"{'🟢' if d > 0 else '🔴'} <b>{SYMBOL_NAME} · M30 · {_side(d)}</b>"
        else:
            head = f"🔄 <b>{SYMBOL_NAME} · M30 · FLIP {_side(e['frm'])} ➜ {_side(d)}</b>"
        rows = [head, LINE]
        if k == "FLIP":
            rows.append(f"Closed   {_side(e['frm'])}  <b>{e['pl_old']:+.2f}$</b>{'  (rest after TP 50%)' if e.get('frm_half') else ''}")
        rows += [f"Setup    <b>{setup_name(e['rule'], d)}</b>",
                 f"Entry    <code>{_p(e['price'])}</code>",
                 f"SL       <code>{_p(e['sl'])}</code>  (-{STOP_USD:.0f}$)"]
        if e.get("target"):
            rows.append(f"TP 50%   <code>{_p(e['target'])}</code>  (+{abs(e['target'] - e['price']):.1f}$ · then SL ➜ entry)")
        else:
            rows.append("TP       Hold · until stop / flip / session close")
        rows += [LINE, f"Reason   {e['why']}"]
        if e.get("count"):
            rows.append(f"Count    {e['count']}")
        rows.append(f"🕒 {_t(e['t'])}")
        return "\n".join(rows)
    if k == "PARTIAL":
        return "\n".join([
            f"💰 <b>{SYMBOL_NAME} · M30 · TP 50% HIT · {_side(e['d'])}</b>", LINE,
            f"Closed   <code>{_p(e['price'])}</code>  <b>+{e['pl']:.2f}$</b>",
            f"SL       ➜ entry <code>{_p(e['entry'])}</code>",
            "Rest     Hold · until stop / flip / session close",
            f"🕒 {_t(e['t'])}"])
    if k == "EXIT":
        why = e["why"]
        icon = "⛔" if why == "Stop loss" else ("⚪" if why.startswith("Break") else "🔔")
        return "\n".join([
            f"{icon} <b>{SYMBOL_NAME} · M30 · {why.upper()} · {_side(e['d'])}</b>", LINE,
            f"Entry    <code>{_p(e['entry'])}</code>",
            f"Exit     <code>{_p(e['price'])}</code>",
            f"Result   <b>{e['pl']:+.2f}$</b>{'  (rest after TP 50%)' if e['half'] else ''}",
            f"🕒 {_t(e['t'])}"])
    return str(e)


def plain(text):
    import re
    return re.sub(r"</?(b|code)>", "", text)


# ---------------------------------------------------------------- main
def event_key(e):
    return f"{e['t']:%Y-%m-%d %H:%M}|{e['kind']}|{e.get('d', 0)}|{e.get('rule', '')}"


def run(send=True):
    df5 = download()
    evs = all_events(df5)
    now = pd.Timestamp.now(tz=NY)
    if send:
        had = bool(load_state().get("_channel_id"))
        resolve_chat_id()
        if not had and load_state().get("_channel_id"):
            tg_send("✅ قناة تنبيهات الذهب اشتغلت - التنبيهات هتوصل هنا (XAU M30)")
    state = load_state()
    sent = set(state.get("sent", []))
    new = 0
    live = set(state.get("live", []))          # trades whose entry message was sent
    for e in evs:
        key = event_key(e)
        if key in sent:
            continue
        too_old = now - e["t"] > pd.Timedelta(minutes=MAX_ALERT_AGE_MIN)
        k = e["kind"]
        if k in ("PARTIAL", "EXIT") and e.get("pid") not in live:
            sent.add(key)                     # entry never sent -> no TP / stop / close message
            continue
        if k == "FLIP" and e.get("old_pid") not in live and not too_old:
            e = dict(e, kind="ENTRY")         # old trade unknown to the channel -> plain entry
        if too_old:
            sent.add(key)                     # too old: remember it, do not send
            continue
        msg = fmt(e)
        print(plain(msg))
        print()
        if not send or tg_send(msg):
            sent.add(key)
            new += 1
            if e.get("pid") and e["kind"] in ("ENTRY", "FLIP"):
                live.add(e["pid"])
    state["sent"] = sorted(sent)[-3000:]
    state["live"] = sorted(live)[-500:]
    save_state(state)
    print(f"[{now:%Y-%m-%d %H:%M} NY] new messages: {new}")


def result_of(evs):
    tot = 0.0
    for e in evs:
        if e["kind"] == "EXIT":
            tot += e["pl"] * (0.5 if e["half"] else 1.0)
        elif e["kind"] == "PARTIAL":
            tot += e["pl"] * PARTIAL_PCT / 100.0
        elif e["kind"] == "FLIP":
            tot += e["pl_old"] * (0.5 if e.get("frm_half") else 1.0)
    return tot


def replay(n, df5=None):
    df5 = download() if df5 is None else df5
    evs = all_events(df5)
    sids = sorted({e["sid"] for e in evs})[-n:]
    sel = [e for e in evs if e["sid"] in sids]
    for e in sel:
        print(plain(fmt(e)))
        print()
    print(f"virtual result of the last {n} sessions (1 oz, before spread): {result_of(sel):+.2f}$")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--replay", type=int, default=0)
    a = ap.parse_args()
    if a.test_telegram:
        print("sent" if tg_send("✅ بوت تنبيهات الذهب شغال") else "failed")
    elif a.replay:
        replay(a.replay)
    else:
        run(send=not a.no_telegram)

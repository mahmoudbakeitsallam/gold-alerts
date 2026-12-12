# -*- coding: utf-8 -*-
"""
Gold M30 alerts -> Telegram  (alerts only, no trades)
=====================================================
Data   : Yahoo Finance gold futures "GC=F", 5-minute bars, built into 30-minute candles.
Session: 18:00 -> 17:00 New York (same trading day as MT5 gold).
Levels : previous session Value Area (VAH / VAL / POC, 70%), previous session high / low,
         daily VWAP (anchored at 18:00 NY, hl2 x volume) and the previous session's VWAP close.

Rules (on each CLOSED 30-minute candle; each alert at most once per direction per session):
  1) Value Area break : price inside VAL..VAH -> no alert.
                         candle closes above VAH -> BUY,  closes below VAL -> SELL.
  2) POC retest       : price was above VAH but has NOT reached the previous session high,
                         then comes back and touches the POC with the VWAP below it -> BUY.
                         Mirror: price was below VAL, has NOT reached the previous session low,
                         comes back up, touches the POC with the VWAP above it -> SELL.
  3) Session break    : candle closes above the previous session HIGH -> STRONG BUY,
                         closes below the previous session LOW -> STRONG SELL.
  4) Extension day    : distance between today's VWAP and the previous VWAP close is at least
                         2x its 20-day average -> only the daily VWAP is used:
                         close crosses VWAP against the move -> REVERSAL,
                         close crosses back with the move      -> CONTINUATION.
                         (rules 1-3 are not used on an extension day)

Run:
  python gold_alerts.py                 check the latest closed candles, send alerts
  python gold_alerts.py --no-telegram   print only
  python gold_alerts.py --test-telegram send a test message
  python gold_alerts.py --levels        print today's levels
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
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID", "")   # empty = found from the first message you send to the bot

SYMBOL = "GC=F"            # Yahoo gold futures (prices are a few $ away from spot XAUUSD)
BAR_MINUTES = 30
VALUE_AREA_PCT = 0.70
PROFILE_STEP = 0.5         # $ per price bin for the volume profile
EXT_MULT = 2.0             # extension day: VWAP distance >= 2x average
EXT_LOOKBACK = 20          # ... of the last 20 sessions
MAX_ALERT_AGE_MIN = 120    # never send alerts for candles older than this (first run / long delays)

STATE_FILE = "gold_alerts_state.json"
NY = "America/New_York"
# ============================================================================


# ---------------------------------------------------------------- data
def download():
    import yfinance as yf
    df = yf.download(SYMBOL, period="45d", interval="5m", auto_adjust=False, progress=False)
    if df is None or not len(df):
        sys.exit("No data from Yahoo")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().astype(float)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.tz_convert(NY)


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


# ---------------------------------------------------------------- rules
def signals_for_session(b, L, vw_prev, avg):
    """b = 30-min candles of one session (closed ones). Returns a list of (time, kind, side, text)."""
    out = []
    was_above_vah = was_below_val = False
    poc_buy_done = poc_sell_done = False
    done = set()                # rules 1 and 3: once per direction per session
    ext_dir = 0                 # +1 up extension, -1 down extension (fixed once detected)
    ext_last_side = None        # which side of VWAP the last close was on during the extension
    c, h, l, vw = b["Close"].values, b["High"].values, b["Low"].values, b["VWAP"].values
    for i in range(len(b)):
        t = b.index[i]
        pc = c[i - 1] if i > 0 else None
        hi_so_far, lo_so_far = h[:i + 1].max(), l[:i + 1].min()

        # ---- rule 4: extension day (VWAP only)
        dist = vw[i] - vw_prev
        if ext_dir == 0 and avg and abs(dist) >= EXT_MULT * avg and (c[i] > L["VAH"] or c[i] < L["VAL"]):
            ext_dir = 1 if dist > 0 else -1
            ext_last_side = 1 if c[i] > vw[i] else -1
            out.append((t, "EXT", "UP" if ext_dir > 0 else "DOWN",
                        f"يوم تمدد {'صاعد' if ext_dir > 0 else 'هابط'}: المسافة بين الـ VWAP وVWAP أمس "
                        f"{abs(dist):.1f}$ (المتوسط {avg:.1f}$). الشغل على الـ VWAP بس."))
            continue
        if ext_dir != 0:
            side = 1 if c[i] > vw[i] else -1
            if side != ext_last_side:
                if side != ext_dir:
                    out.append((t, "REV", "SELL" if ext_dir > 0 else "BUY",
                                f"انعكاس: الشمعة قفلت {'تحت' if side < 0 else 'فوق'} الـ VWAP ({vw[i]:.2f})"))
                else:
                    out.append((t, "CONT", "BUY" if ext_dir > 0 else "SELL",
                                f"استمرار: الشمعة رجعت قفلت {'فوق' if side > 0 else 'تحت'} الـ VWAP ({vw[i]:.2f})"))
                ext_last_side = side
            continue

        # ---- rule 3: previous session high / low
        if "SB" not in done and pc is not None and pc <= L["H"] < c[i]:
            done.add("SB")
            out.append((t, "SESS", "BUY", f"شراء قوي: قفل فوق قمة الجلسة اللي فاتت ({L['H']:.2f})"))
        if "SS" not in done and pc is not None and pc >= L["L"] > c[i]:
            done.add("SS")
            out.append((t, "SESS", "SELL", f"بيع قوي: قفل تحت قاع الجلسة اللي فاتت ({L['L']:.2f})"))

        # ---- rule 1: value area break
        if "VB" not in done and (pc is None or pc <= L["VAH"]) and c[i] > L["VAH"]:
            done.add("VB")
            out.append((t, "VA", "BUY", f"شراء: قفل فوق الـ VAH ({L['VAH']:.2f})"))
        if "VS" not in done and (pc is None or pc >= L["VAL"]) and c[i] < L["VAL"]:
            done.add("VS")
            out.append((t, "VA", "SELL", f"بيع: قفل تحت الـ VAL ({L['VAL']:.2f})"))

        # ---- rule 2: back to the POC
        if (was_above_vah and not poc_buy_done and hi_so_far < L["H"]
                and l[i] <= L["POC"] <= h[i] and vw[i] < L["POC"]):
            out.append((t, "POC", "BUY", f"شراء: رجع لمس الـ POC ({L['POC']:.2f}) والـ VWAP تحته ({vw[i]:.2f})"))
            poc_buy_done = True
        if (was_below_val and not poc_sell_done and lo_so_far > L["L"]
                and l[i] <= L["POC"] <= h[i] and vw[i] > L["POC"]):
            out.append((t, "POC", "SELL", f"بيع: رجع لمس الـ POC ({L['POC']:.2f}) والـ VWAP فوقه ({vw[i]:.2f})"))
            poc_sell_done = True

        if c[i] > L["VAH"]:
            was_above_vah = True
        if c[i] < L["VAL"]:
            was_below_val = True
    return out


def all_signals(df5, now=None):
    bars, lv, prev, avg_move = build(df5)
    now = now or pd.Timestamp.now(tz=NY)
    closed = bars[bars.index + pd.Timedelta(minutes=BAR_MINUTES) <= now]
    out = []
    for s, b in closed.groupby("sid"):
        if s not in prev:
            continue
        p = prev[s]
        for sig in signals_for_session(b, lv[p], lv[p]["VWAP_close"], avg_move.get(s)):
            out.append(sig + (b.loc[sig[0], "Close"],))
    return out, bars, lv, prev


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


ICON = {"BUY": "🟢", "SELL": "🔴", "UP": "🚀", "DOWN": "🪂"}
NAME = {"VA": "كسر منطقة القيمة", "POC": "رجوع للـ POC", "SESS": "كسر الجلسة اللي فاتت",
        "EXT": "يوم تمدد", "REV": "انعكاس على الـ VWAP", "CONT": "استمرار على الـ VWAP"}


def fmt(sig):
    t, kind, side, text, close = sig
    return (f"{ICON.get(side, '')} <b>الذهب XAU - {NAME[kind]}</b>\n{text}\n"
            f"الإغلاق {close:.2f} | شمعة {t:%Y-%m-%d %H:%M} نيويورك (M30)")


# ---------------------------------------------------------------- main
def run(send=True):
    df5 = download()
    sigs, bars, lv, prev = all_signals(df5)
    now = pd.Timestamp.now(tz=NY)
    if send:
        had = bool(load_state().get("_channel_id"))
        resolve_chat_id()
        if not had and load_state().get("_channel_id"):
            tg_send("✅ قناة تنبيهات الذهب اشتغلت - التنبيهات هتوصل هنا (XAU M30)")
    state = load_state()
    sent = set(state.get("sent", []))
    new = []
    for s in sigs:
        key = f"{s[0]:%Y-%m-%d %H:%M}|{s[1]}|{s[2]}"
        if key in sent:
            continue
        if now - (s[0] + pd.Timedelta(minutes=BAR_MINUTES)) > pd.Timedelta(minutes=MAX_ALERT_AGE_MIN):
            sent.add(key)          # too old: remember it but do not send
            continue
        new.append((key, s))
    for key, s in new:
        print(fmt(s).replace("<b>", "").replace("</b>", ""))
        print("-" * 40)
        if not send or tg_send(fmt(s)):
            sent.add(key)
    state["sent"] = sorted(sent)[-2000:]
    save_state(state)
    last = bars.index[-1]
    print(f"[{now:%Y-%m-%d %H:%M} NY] last candle {last:%H:%M} | new alerts: {len(new)}")


def print_levels():
    df5 = download()
    _, bars, lv, prev = all_signals(df5)
    s = bars["sid"].iloc[-1]
    if s in prev:
        L = lv[prev[s]]
        print(f"Session {s}: VAH {L['VAH']:.2f}  POC {L['POC']:.2f}  VAL {L['VAL']:.2f}  "
              f"prev H {L['H']:.2f}  prev L {L['L']:.2f}  prev VWAP {L['VWAP_close']:.2f}  "
              f"VWAP now {bars['VWAP'].iloc[-1]:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--test-telegram", action="store_true")
    ap.add_argument("--levels", action="store_true")
    a = ap.parse_args()
    if a.test_telegram:
        print("sent" if tg_send("✅ بوت تنبيهات الذهب شغال") else "failed")
    elif a.levels:
        print_levels()
    else:
        run(send=not a.no_telegram)

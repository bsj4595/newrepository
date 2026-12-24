"""Personal NSE stock alert: 5% move + EMA 25/50/100/200 + Supertrend D/W/M + volume above 20-day average.
Data comes from Yahoo Finance (free, unofficial, can be delayed or have gaps)."""
import io
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

# ===== SETTINGS you can change =====
MOVE_PERCENT = 5.0      # alert when price is up this much today
MIN_VOLUME = 100000     # skip very thinly traded stocks
ST_PERIOD = 7           # Supertrend period
ST_MULT = 3.0           # Supertrend multiplier
# ===================================

TEST_MODE = os.getenv("TEST_MODE") == "true"
TODAY = datetime.now(ZoneInfo("Asia/Kolkata")).date()
SENT_FILE = "sent.txt"
LIST_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"


def get_symbols():
    """All NSE shares. If NSE blocks the download, use EQUITY_L.csv uploaded to your repository."""
    try:
        r = requests.get(LIST_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        r.raise_for_status()
        table = pd.read_csv(io.StringIO(r.text))
    except Exception as err:
        print("Could not download the NSE list:", err)
        table = pd.read_csv("EQUITY_L.csv")
    table.columns = [c.strip() for c in table.columns]
    table = table[table["SERIES"].str.strip().isin(["EQ", "BE"])]
    return [s.strip() + ".NS" for s in table["SYMBOL"]]


def find_movers(symbols):
    """Quick first pass: only look at the last few days to find today's big movers."""
    movers, received = [], 0
    for i in range(0, len(symbols), 200):
        batch = symbols[i:i + 200]
        data = yf.download(batch, period="10d", group_by="ticker", auto_adjust=False,
                           progress=False, threads=True)
        for s in batch:
            try:
                d = data[s].dropna(subset=["Close"])
                if len(d) < 2:
                    continue
                received += 1
                if not TEST_MODE and d.index[-1].date() != TODAY:
                    continue  # holiday or old data
                change = (d["Close"].iloc[-1] / d["Close"].iloc[-2] - 1) * 100
                if change >= MOVE_PERCENT and d["Volume"].iloc[-1] > MIN_VOLUME:
                    movers.append(s)
            except KeyError:
                continue
    print(f"Got prices for {received} of {len(symbols)} stocks, {len(movers)} movers")
    if received < len(symbols) * 0.5:
        raise RuntimeError("Too much price data is missing (Yahoo may be limiting requests).")
    return movers


def supertrend_is_up(d):
    """True if the latest candle is in a Supertrend uptrend."""
    if len(d) <= ST_PERIOD:
        return False
    high, low, close = d["High"], d["Low"], d["Close"]
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / ST_PERIOD, adjust=False, min_periods=ST_PERIOD).mean()
    mid = (high + low) / 2
    upper, lower = (mid + ST_MULT * atr).tolist(), (mid - ST_MULT * atr).tolist()
    c = close.tolist()
    up = True
    start = ST_PERIOD - 1
    for i in range(start + 1, len(c)):
        # bands only move in the direction of the trend
        if not (upper[i] < upper[i - 1] or c[i - 1] > upper[i - 1]):
            upper[i] = upper[i - 1]
        if not (lower[i] > lower[i - 1] or c[i - 1] < lower[i - 1]):
            lower[i] = lower[i - 1]
        if c[i] > upper[i - 1]:
            up = True
        elif c[i] < lower[i - 1]:
            up = False
    return up


def candles(d, rule):
    """Turn daily candles into weekly or monthly candles."""
    return d.resample(rule).agg({"High": "max", "Low": "min", "Close": "last"}).dropna()


def check(d):
    """Return a short summary if the stock passes every filter, otherwise None."""
    d = d.dropna(subset=["High", "Low", "Close"])
    if len(d) < 200:
        return None  # not enough history for EMA 200
    close, volume = d["Close"], d["Volume"]
    price = close.iloc[-1]
    change = (price / close.iloc[-2] - 1) * 100
    avg_volume = volume.rolling(20).mean().iloc[-1]
    if change < MOVE_PERCENT or volume.iloc[-1] <= max(avg_volume, MIN_VOLUME):
        return None
    for n in (25, 50, 100, 200):
        if price <= close.ewm(span=n, adjust=False).mean().iloc[-1]:
            return None
    for frame in (d, candles(d, "W-FRI"), candles(d, "ME")):
        if not supertrend_is_up(frame):
            return None
    return f"Rs {price:.2f}  +{change:.1f}%  volume {volume.iloc[-1] / avg_volume:.1f}x average"


def send(text):
    import re
    raw = "".join(os.environ.get("TELEGRAM_TOKEN", "").split())
    match = re.search(r"\d{5,}:[A-Za-z0-9_-]{30,}", raw)
    if not match:
        raise RuntimeError("TELEGRAM_TOKEN secret does not contain a complete bot token.")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    url = f"https://api.telegram.org/bot{match.group()}/sendMessage"
    r = requests.post(url, data={"chat_id": chat_id, "text": text}, timeout=30)
    if not r.ok:
        raise RuntimeError(f"Telegram refused the message: {r.text}")


def main():
    already = set()
    if os.path.exists(SENT_FILE):
        with open(SENT_FILE) as f:
            already = set(f.read().split())

    found = []
    for s in find_movers(get_symbols()):
        key = f"{TODAY}:{s}"
        if key in already and not TEST_MODE:
            continue
        try:
            d = yf.Ticker(s).history(period="max", auto_adjust=False)
            result = check(d)
        except Exception as err:
            print(s, "skipped:", err)
            continue
        if result:
            found.append((key, f"{s[:-3]}: {result}"))

    if not found:
        print("No new matches.")
        if TEST_MODE:
            send("Test OK: scanner ran, no stock matched on the last trading day.")
        return

    title = "TEST - last trading day" if TEST_MODE else "New matches today"
    for i in range(0, len(found), 40):
        send(title + "\n\n" + "\n".join(line for _, line in found[i:i + 40]))
    if not TEST_MODE:
        with open(SENT_FILE, "a") as f:
            f.writelines(key + "\n" for key, _ in found)


if __name__ == "__main__":
    main()

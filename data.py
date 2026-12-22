"""Download daily price history from Yahoo Finance into data/<TICKER>.csv."""

import csv
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"
TICKER = re.compile(r"\^?[A-Z0-9][A-Z0-9.=-]{0,14}")
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?{}"


def clean_ticker(text):
    ticker = text.strip().upper()
    if not TICKER.fullmatch(ticker):
        raise ValueError(f"not a ticker symbol: {text!r}")
    return ticker


def parse_chart(payload, now=None):
    """Turn a chart response into [(date, close, adjusted close)], completed days only."""
    result = payload["chart"]["result"][0]
    meta = result["meta"]
    offset = meta["gmtoffset"]
    closes = result["indicators"]["quote"][0]["close"]
    adjusted = result["indicators"].get("adjclose", [{"adjclose": closes}])[0]["adjclose"]

    def day(stamp):
        # gmtoffset is today's. For bars stamped near local midnight (currencies) the
        # offset in summer or winter differs by an hour, so allow for that.
        return datetime.fromtimestamp(stamp + offset + 7200, timezone.utc).date()

    rows = {day(t): (c, a) for t, c, a in zip(result["timestamp"], closes, adjusted)
            if c is not None and a is not None and c > 0 and a > 0}

    # A bar for a session still trading is not a close yet.
    session = meta.get("currentTradingPeriod", {}).get("regular")
    if session and (now or time.time()) < session["end"]:
        rows.pop(day(session["start"]), None)
    return [(d, *rows[d]) for d in sorted(rows)]


def fetch(ticker, refresh=False, data_dir=DATA_DIR):
    """Return the CSV path for a ticker, downloading at most once a day unless refreshed."""
    ticker = clean_ticker(ticker)
    path = Path(data_dir) / f"{ticker}.csv"
    if not refresh and path.exists() and date.fromtimestamp(path.stat().st_mtime) == date.today():
        return path

    query = urllib.parse.urlencode({"period1": 0, "period2": int(time.time()), "interval": "1d",
                                    "events": "div,splits"})
    request = urllib.request.Request(URL.format(urllib.parse.quote(ticker), query),
                                     headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            rows = parse_chart(json.load(response))
    except urllib.error.HTTPError as err:
        reason = {404: "unknown ticker", 429: "Yahoo is rate limiting; try again later"}
        raise ValueError(f"{ticker}: {reason.get(err.code, f'download failed (HTTP {err.code})')}") from err
    except (urllib.error.URLError, http.client.HTTPException, ConnectionError, TimeoutError) as err:
        raise ValueError(f"{ticker}: could not reach Yahoo Finance ({err})") from err
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as err:
        raise ValueError(f"{ticker}: Yahoo sent no usable price history") from err
    if not rows:
        raise ValueError(f"{ticker}: no prices returned")

    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Date", "Close", "Adj Close"])
            writer.writerows((d, f"{c:.6f}", f"{a:.6f}") for d, c, a in rows)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
    return path

"""Local web app: python app.py, then open http://127.0.0.1:8765"""

import argparse
import json
import sys
import traceback
from datetime import date
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np

import data
import forecast as f
from density import HORIZONS, TRADING_DAYS

ROOT = Path(__file__).resolve().parent
FILES = {"/": ("index.html", "text/html; charset=utf-8"),
         "/charts.js": ("charts.js", "text/javascript; charset=utf-8")}


def load(ticker, refresh=False):
    path = data.fetch(ticker, refresh)
    dates, closes = f.load_prices(path)
    if len(closes) < 501:
        raise ValueError(f"need at least 501 daily prices to fit, {ticker} has {len(closes)}")
    return path, dates, closes


@lru_cache(maxsize=16)
def run_forecast(path, stamp, drift):
    """Cached on the file's modification time, so refreshed data is refitted."""
    dates, closes = f.load_prices(path)
    returns = np.diff(np.log(closes))
    model = f.fit(returns)
    mu = returns.mean() if drift == "sample" else 0.0
    grid, z, quantiles = f.forecast(model, returns, drift=mu, points=61)
    last = float(closes[-1])
    prices = {h: (last * np.exp(q)).round(6).tolist() for h, q in quantiles.items()}
    return {
        "first": str(dates[0]), "date": str(dates[-1]), "count": len(closes), "last": last,
        "volNow": float(np.sqrt(f.next_variance(model, returns) * TRADING_DAYS) / f.SCALE),
        "volLong": f.long_run_volatility(model),
        "nu": float(model["nu"]),
        "quantiles": list(f.QUANTILES),
        "table": [{"days": h, "prices": prices[h]} for h in f.REPORT_DAYS],
        "history": {"dates": [str(d) for d in dates[-189:]], "closes": closes[-189:].round(6).tolist()},
        "fan": [prices[h] for h in sorted(prices)],
        "surface": {"horizons": HORIZONS.tolist(), "returns": grid.round(6).tolist(),
                    "density": z.round(5).tolist()},
        "warnings": f.data_warnings(dates, closes),
    }


@lru_cache(maxsize=16)
def run_backtest(path, stamp, drift):
    _, closes = f.load_prices(path)
    returns = np.diff(np.log(closes))
    results = []
    for h in f.REPORT_DAYS:
        try:
            r = f.backtest(returns, h, drift=drift)
        except ValueError:
            continue                    # history too short for this horizon
        results.append({k: (None if np.isnan(v) else float(v)) for k, v in r.items()})
    if not results:
        raise ValueError("price history is too short to backtest")
    return {"results": results}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Refuse other host names, so a web page cannot reach this server by DNS rebinding.
        port = self.server.server_address[1]
        if self.headers.get("Host") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return self.send(HTTPStatus.FORBIDDEN, "text/plain", b"forbidden")
        url = urlsplit(self.path)
        if url.path in FILES:
            name, kind = FILES[url.path]
            return self.send(HTTPStatus.OK, kind, (ROOT / name).read_bytes())
        work = {"/api/forecast": run_forecast, "/api/backtest": run_backtest}.get(url.path)
        if work is None:
            return self.send(HTTPStatus.NOT_FOUND, "text/plain", b"not found")
        # Another site open in the browser must not be able to start downloads here.
        if self.headers.get("Sec-Fetch-Site") not in (None, "same-origin", "none"):
            return self.send(HTTPStatus.FORBIDDEN, "text/plain", b"forbidden")
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            drift = query.get("drift", "zero")
            if drift not in ("zero", "sample"):
                raise ValueError("drift must be zero or sample")
            ticker = data.clean_ticker(query.get("ticker", ""))
            path, dates, _ = load(ticker, query.get("refresh") == "1")
            body = {"ticker": ticker, **work(path, path.stat().st_mtime_ns, drift)}
            age = (date.today() - dates[-1]).days
            if url.path == "/api/forecast" and age > 7:
                body["warnings"] = [*body["warnings"], f"The last close is {age} days old."]
            status = HTTPStatus.OK
        except (ValueError, RuntimeError, OSError) as err:
            body, status = {"error": str(err)}, HTTPStatus.BAD_REQUEST
        except Exception as err:        # still answer, so the page can show something
            traceback.print_exc(file=sys.stderr)
            body = {"error": f"internal error: {type(err).__name__}: {err}"}
            status = HTTPStatus.INTERNAL_SERVER_ERROR
        self.send(status, "application/json", json.dumps(body).encode())

    def send(self, status, kind, body):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main():
    p = argparse.ArgumentParser(description="Trajectory forecaster web app")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Trajectory is running at http://127.0.0.1:{args.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

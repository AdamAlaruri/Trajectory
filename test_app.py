"""Offline tests for downloading and the web app."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import numpy as np

import app
import data
from test_forecast import synthetic


def stamp(day):
    return int(datetime(2024, 1, day, 14, 30, tzinfo=timezone.utc).timestamp())


def chart(session_end):
    return {"chart": {"result": [{
        "meta": {"gmtoffset": -18000,
                 "currentTradingPeriod": {"regular": {"start": stamp(4), "end": session_end}}},
        "timestamp": [stamp(2), stamp(3), stamp(4)],
        "indicators": {"quote": [{"close": [10.0, None, 12.0]}],
                       "adjclose": [{"adjclose": [9.0, None, 12.0]}]},
    }]}}


class DataTests(unittest.TestCase):
    def test_skips_missing_and_unfinished_days(self):
        open_now = data.parse_chart(chart(stamp(4) + 3600), now=stamp(4) + 60)
        self.assertEqual([str(r[0]) for r in open_now], ["2024-01-02"])
        closed = data.parse_chart(chart(stamp(4) + 3600), now=stamp(4) + 7200)
        self.assertEqual([str(r[0]) for r in closed], ["2024-01-02", "2024-01-04"])

    def test_midnight_bars_keep_their_date_across_clock_changes(self):
        # A London currency bar for 3 July is stamped 23:00 UTC on 2 July; read in winter.
        summer = int(datetime(2024, 7, 2, 23, tzinfo=timezone.utc).timestamp())
        payload = {"chart": {"result": [{"meta": {"gmtoffset": 0}, "timestamp": [summer],
                                         "indicators": {"quote": [{"close": [1.27]}]}}]}}
        self.assertEqual(str(data.parse_chart(payload)[0][0]), "2024-07-03")

    def test_ticker_cannot_escape_the_data_folder(self):
        for bad in ("../x", "a/b", "a\\b", "..", "", "A" * 30):
            with self.assertRaises(ValueError):
                data.clean_ticker(bad)
        for good in ("spy", "BRK-B", "^GSPC", "EURUSD=X", "VOD.L"):
            self.assertEqual(data.clean_ticker(good), good.upper())


class LongRunTests(unittest.TestCase):
    def test_no_long_run_volatility_at_the_stability_limit(self):
        self.assertIsNone(app.f.long_run_volatility({"persistence": 0.999, "omega": 0.07}))
        self.assertAlmostEqual(app.f.long_run_volatility({"persistence": 0.9, "omega": 0.1}), 0.1587, 3)


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name) / "TEST.csv"
        prices = 100 * np.exp(np.cumsum(synthetic(900)))
        days = np.busday_offset("2020-01-01", np.arange(900), roll="forward")
        cls.path.write_text("Date,Close\n" + "".join(f"{d},{p:.4f}\n" for d, p in zip(days, prices)))
        cls.patch = mock.patch.object(data, "fetch", lambda ticker, refresh=False: cls.path)
        cls.patch.start()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        cls.server.RequestHandlerClass.log_message = lambda *a: None
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.patch.stop()
        cls.folder.cleanup()

    def get(self, path, headers={}):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, headers=headers)) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    def test_page_and_forecast(self):
        self.assertIn(b"Trajectory", self.get("/")[1])
        status, body = self.get("/api/forecast?ticker=test")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual([r["days"] for r in result["table"]], [5, 21, 63])
        surface = result["surface"]
        self.assertEqual(np.shape(surface["density"]), (len(surface["horizons"]), len(surface["returns"])))
        self.assertEqual(np.shape(result["fan"]), (63, 7))
        self.assertEqual(result["fan"][20], result["table"][1]["prices"])
        self.assertEqual(len(result["history"]["dates"]), len(result["history"]["closes"]))
        self.assertIn(b"Surface3D", self.get("/charts.js")[1])

    def test_backtest(self):
        status, body = self.get("/api/backtest?ticker=test&drift=sample")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["results"])

    def test_rejects_bad_input_and_foreign_hosts(self):
        self.assertEqual(self.get("/api/forecast?ticker=../x")[0], 400)
        self.assertEqual(self.get("/api/forecast?ticker=test&drift=up")[0], 400)
        self.assertEqual(self.get("/data/TEST.csv")[0], 404)
        self.assertEqual(self.get("/", {"Host": "evil.example"})[0], 403)
        self.assertEqual(self.get("/api/forecast?ticker=test", {"Sec-Fetch-Site": "cross-site"})[0], 403)


if __name__ == "__main__":
    unittest.main()

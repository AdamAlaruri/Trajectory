# Trajectory

Forecasts how far a price could plausibly move over the next 5 to 63 trading days.

## Run

    pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:8765 and enter a ticker. Price history is downloaded from
Yahoo Finance into `data/`, at most once a day unless you ask for it again.

## The 3D surfaces

Drag to rotate, click then scroll (or pinch) to zoom, hover for values,
double-click to reset. There are two: the forecast for your ticker, and the
original constant-volatility chart with volatility and drift sliders.

From the command line:

    python forecast.py SPY --backtest
    python forecast.py my_prices.csv --drift sample

## Files

| File | What it does |
|---|---|
| `app.py`, `index.html` | local web app |
| `charts.js` | interactive 3D surface and fan chart, no libraries |
| `forecast.py` | model fit, simulation, backtest |
| `data.py` | price download |
| `density.py` | density surface plot; alone, redraws the original 40% volatility chart |

## Model

GJR-GARCH(1,1) with Student-t shocks, fitted by maximum likelihood to daily log
returns. Volatility clusters, falls can raise it more than rises, tails are fat.

## Limits

- It forecasts the width and shape of the range, not the direction.
- Drift is zero unless you choose the historical average, which is noisy.
- It knows nothing about earnings, news or anything not already in past prices.
- Assets that trade every day (crypto) are annualised as if they had 252 days.
- Yahoo's endpoint is unofficial and may change or refuse requests.
- Not investment advice.

## Test

    python -m unittest

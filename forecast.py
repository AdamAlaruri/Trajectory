"""Forecast the distribution of an asset's log return from its daily close prices.

Model: GJR-GARCH(1,1) with Student-t shocks, fitted by maximum likelihood.
Volatility clusters, falls can raise it more than rises do, and tails are fat.
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

from data import fetch
from density import HORIZONS, TRADING_DAYS, plot_surface

SCALE = 100.0                           # fit in percent, for a well-conditioned optimiser
REPORT_DAYS = (5, 21, 63)
QUANTILES = (0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99)


# ---------------------------------------------------------------- data

def load_prices(path):
    """Return (dates, closes), oldest first, from a CSV with Date and Close columns."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        names = {n.strip().lower(): n for n in reader.fieldnames or []}
        date_col = names.get("date")
        close_col = next((names[k] for k in ("adj close", "adj_close", "close/last", "close", "price")
                          if k in names), None)
        if date_col is None or close_col is None:
            raise ValueError(f"need Date and Close columns, found {reader.fieldnames}")
        rows = {}
        for line, row in enumerate(reader, start=2):
            raw = (row[close_col] or "").strip().replace("$", "").replace(",", "")
            if raw.lower() in ("", "null", "nan", "n/a"):
                continue
            date = _parse_date((row[date_col] or "").strip(), line)
            price = float(raw)
            if not price > 0:
                raise ValueError(f"line {line}: price must be positive, got {price}")
            if date in rows and rows[date] != price:
                raise ValueError(f"line {line}: two different prices for {date}")
            rows[date] = price
    dates = sorted(rows)
    return dates, np.array([rows[d] for d in dates])


def _parse_date(text, line):
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d"):
        try:
            return datetime.strptime(text[:10], fmt).date()
        except ValueError:
            pass
    raise ValueError(f"line {line}: unrecognised date {text!r} (use YYYY-MM-DD or MM/DD/YYYY)")


def data_warnings(dates, closes):
    """Things about a price series that would make its forecast doubtful."""
    out = []
    gap = max(((b - a).days for a, b in zip(dates, dates[1:])), default=0)
    if gap > 10:
        out.append(f"The data has a gap of {gap} days; the model assumes consecutive trading days.")
    big = np.diff(np.log(closes))
    if len(big) and np.abs(big).max() > 0.25:
        i = int(np.abs(big).argmax())
        out.append(f"The largest one-day log move is {big[i]:+.2f} on {dates[i + 1]}. "
                   "If that was not a real move, the data may have an unadjusted split.")
    return out


# ---------------------------------------------------------------- model

def t_pdf(x, scale, nu):
    """Density of a Student-t shock rescaled to have standard deviation `scale`."""
    s2 = scale**2 * (nu - 2)
    log_c = gammaln((nu + 1) / 2) - gammaln(nu / 2)
    return np.exp(log_c - 0.5 * np.log(np.pi * s2) - (nu + 1) / 2 * np.log1p(x**2 / s2))


def variances(params, e, v0):
    """Conditional variance for each observation, plus one step past the end."""
    omega, alpha, gamma, beta, _ = params
    u = omega + (alpha + gamma * (e < 0)) * e**2
    tail, _ = lfilter([1.0], [1.0, -beta], u, zi=[beta * v0])
    return np.concatenate(([v0], tail))


def fit(returns):
    """Maximum-likelihood fit. Returns a dict with the parameters in percent units."""
    e = returns * SCALE                 # zero conditional mean
    v0 = np.mean(e**2)
    if v0 == 0:
        raise ValueError("the price never changes")

    def nll(p):
        v = variances(p, e, v0)[:-1]
        if not np.all(v > 0):
            return 1e12
        return -np.sum(np.log(t_pdf(e, np.sqrt(v), p[4]) + 1e-300))

    bounds = [(1e-6 * v0, 10 * v0), (0, 0.5), (-0.3, 0.5), (0, 0.999), (2.1, 100)]
    constraints = [
        {"type": "ineq", "fun": lambda p: 0.999 - p[1] - p[2] / 2 - p[3]},   # stationary
        {"type": "ineq", "fun": lambda p: p[1] + p[2]},                      # variance stays positive
    ]
    best = None
    for alpha, gamma, beta, nu in [(0.05, 0.05, 0.90, 8), (0.10, 0.0, 0.80, 5), (0.02, 0.10, 0.90, 15)]:
        start = [v0 * (1 - alpha - gamma / 2 - beta), alpha, gamma, beta, nu]
        res = minimize(nll, start, method="SLSQP", bounds=bounds, constraints=constraints,
                       options={"maxiter": 500, "ftol": 1e-10})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError(f"model fit did not converge: {res.message}")
    omega, alpha, gamma, beta, nu = best.x
    return {"params": best.x, "v0": v0, "omega": omega, "alpha": alpha, "gamma": gamma,
            "beta": beta, "nu": nu, "persistence": alpha + gamma / 2 + beta}


def next_variance(model, returns):
    """Variance (percent^2) of the return following the last one given."""
    return variances(model["params"], returns * SCALE, model["v0"])[-1]


def long_run_volatility(model):
    """Annual volatility the model reverts to, or None if the data does not pin it down.

    Near persistence 1 the formula divides by almost zero and means nothing.
    """
    if model["persistence"] > 0.998:
        return None
    return float(np.sqrt(model["omega"] / (1 - model["persistence"]) * TRADING_DAYS) / SCALE)


def simulate(model, v_next, horizons, paths=50_000, drift=0.0, seed=0):
    """Simulate forward. drift is the mean daily log return.

    Yields (h, total, mean, scale) for each h in horizons: `total` is the simulated
    h-day log return, and the day-h step of each path is a t with that mean and scale.
    Averaging the t densities gives a smooth density without a kernel bandwidth.
    """
    omega, alpha, gamma, beta, nu = model["params"]
    rng = np.random.default_rng(seed)
    wanted = set(int(h) for h in horizons)
    total = np.zeros(paths)
    v = np.full(paths, v_next)
    for h in range(1, max(wanted) + 1):
        e = np.sqrt(v * (nu - 2) / nu) * rng.standard_t(nu, paths)
        previous = total
        total = previous + drift + e / SCALE
        if h in wanted:
            yield h, total, previous + drift, np.sqrt(v) / SCALE
        v = omega + (alpha + gamma * (e < 0)) * e**2 + beta * v


def density_on(grid, mean, scale, nu):
    """Average the per-path t densities over `grid`, in chunks to limit memory."""
    out = np.zeros(len(grid))
    for i in range(0, len(mean), 10_000):
        m, s = mean[i:i + 10_000, None], scale[i:i + 10_000, None]
        out += t_pdf(grid[None, :] - m, s, nu).sum(axis=0)
    return out / len(mean)


def forecast(model, returns, horizons=HORIZONS, paths=50_000, drift=0.0, seed=0, points=41):
    """Return (grid, densities[horizon, grid], {h: quantiles of the log return}).

    Quantiles cover every day up to the furthest horizon.
    """
    v_next = next_variance(model, returns)
    surface_days = set(int(h) for h in horizons)
    wanted = range(1, max(surface_days | set(REPORT_DAYS)) + 1)

    # Size the grid from a quick pilot run so calm and wild assets both fit.
    *_, (_, pilot, _, _) = simulate(model, v_next, [max(wanted)], 5_000, drift, seed + 1)
    half = np.quantile(np.abs(pilot), 0.99)
    grid = np.linspace(-half, half, points)

    z, quantiles = {}, {}
    for h, total, mean, scale in simulate(model, v_next, wanted, paths, drift, seed):
        quantiles[h] = np.quantile(total, QUANTILES)
        if h in surface_days:
            z[h] = density_on(grid, mean, scale, model["nu"])
    return grid, np.array([z[int(h)] for h in horizons]), quantiles


# ---------------------------------------------------------------- backtest

def backtest(returns, h, min_train=750, refit_every=63, paths=20_000, window=252, drift="zero"):
    """Walk forward over non-overlapping h-day windows, using only past data.

    Compares the model with a Gaussian using trailing one-year volatility. With
    drift="sample", both are centred on the average daily return known at the time.
    """
    rows = []
    model, fitted_at = None, None
    for origin in range(min_train, len(returns) - h + 1, h):
        past = returns[:origin]
        if model is None or origin - fitted_at >= refit_every:
            try:
                model, fitted_at = fit(past), origin
            except RuntimeError:
                if model is None:
                    raise               # nothing earlier to fall back on
        actual = returns[origin:origin + h].sum()
        mu = past.mean() if drift == "sample" else 0.0
        *_, (_, total, mean, scale) = simulate(model, next_variance(model, past), [h], paths, mu, origin)
        dens = density_on(np.array([actual]), mean, scale, model["nu"])[0]

        sd = np.sqrt(np.mean(past[-window:] ** 2) * h)
        centre = mu * h
        base = np.exp(-0.5 * ((actual - centre) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        lo, hi = np.quantile(total, [0.05, 0.95])
        rows.append((np.log(dens + 1e-300), np.log(base + 1e-300),
                     actual < lo, actual > hi,
                     actual < centre - 1.6449 * sd, actual > centre + 1.6449 * sd))
    if not rows:
        raise ValueError(f"backtest needs more than {min_train + h} returns, have {len(returns)}")
    a = np.array(rows, dtype=float)
    diff = a[:, 0] - a[:, 1]
    return {
        "h": h, "n": len(a),
        "edge": diff.mean(),
        "edge_se": diff.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.nan,
        "model_below": a[:, 2].mean(), "model_above": a[:, 3].mean(),
        "base_below": a[:, 4].mean(), "base_above": a[:, 5].mean(),
    }


def print_backtest(results):
    print("\nBacktest (walk-forward, each tail should be hit 5% of the time)")
    print("  days   windows   model low/high   Gaussian low/high   log-score edge (+/- 1 s.e.)")
    for r in results:
        print(f"  {r['h']:>4}   {r['n']:>7}   {r['model_below']:>6.1%} / {r['model_above']:<6.1%}"
              f"  {r['base_below']:>8.1%} / {r['base_above']:<6.1%}"
              f"     {r['edge']:+.3f} +/- {r['edge_se']:.3f}")
    print("  A positive edge favours the model; within about 2 s.e. of zero it is not shown to be better.")


# ---------------------------------------------------------------- command line

def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("prices", help="ticker symbol, or a CSV with Date and Close (or Adj Close) columns")
    p.add_argument("--out", help="figure to write (default: <prices>_forecast.pdf)")
    p.add_argument("--drift", choices=("zero", "sample"), default="zero",
                   help="mean daily log return: zero, or the historical average")
    p.add_argument("--paths", type=int, default=50_000, help="simulated paths")
    p.add_argument("--backtest", action="store_true", help="also test on past data (slower)")
    args = p.parse_args()
    if args.paths < 1000:
        p.error("--paths must be at least 1000")

    try:
        source = Path(args.prices)
        if source.suffix.lower() != ".csv":
            source = fetch(args.prices)
        dates, closes = load_prices(source)
    except (OSError, ValueError) as err:
        p.error(str(err))
    returns = np.diff(np.log(closes))
    if len(returns) < 500:
        p.error(f"need at least 501 daily prices to fit, got {len(closes)}")
    for warning in data_warnings(dates, closes):
        print(f"warning: {warning}")

    model = fit(returns)
    drift = returns.mean() if args.drift == "sample" else 0.0
    grid, z, quantiles = forecast(model, returns, paths=args.paths, drift=drift)

    last = closes[-1]
    now = np.sqrt(next_variance(model, returns) * TRADING_DAYS) / SCALE
    longrun = long_run_volatility(model)
    print(f"{len(closes)} closes, {dates[0]} to {dates[-1]}, last {last:,.2f}")
    print(f"volatility now {now:.1%} a year, long-run {'not pinned down' if longrun is None else f'{longrun:.1%}'}")
    print(f"alpha {model['alpha']:.3f}  gamma {model['gamma']:.3f}  beta {model['beta']:.3f}  "
          f"tail nu {model['nu']:.1f}  persistence {model['persistence']:.3f}")

    print("\nForecast price by trading days ahead")
    print("  days " + "".join(f"{f'{q:.0%}':>11}" for q in QUANTILES))
    for h in REPORT_DAYS:
        print(f"  {h:>4} " + "".join(f"{last * np.exp(q):>11,.2f}" for q in quantiles[h]))

    out = args.out or f"{Path(args.prices).stem}_forecast.pdf"
    plot_surface(z, HORIZONS, grid).savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.3)
    print(f"\nwrote {out}")

    if args.backtest:
        results = []
        for h in REPORT_DAYS:
            try:
                results.append(backtest(returns, h, drift=args.drift))
            except ValueError as err:
                print(f"{h}-day {err}")
        if results:
            print_backtest(results)


if __name__ == "__main__":
    main()

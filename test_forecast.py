"""Run with: python -m unittest -v"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

import forecast as f
from density import density

TRUE = np.array([0.05, 0.03, 0.10, 0.88, 7.0])   # omega, alpha, gamma, beta, nu (percent units)


def synthetic(n, seed=1, params=TRUE):
    """Daily log returns drawn from the model itself."""
    omega, alpha, gamma, beta, nu = params
    rng = np.random.default_rng(seed)
    v = omega / (1 - alpha - gamma / 2 - beta)
    out = np.empty(n)
    for i in range(n):
        e = np.sqrt(v * (nu - 2) / nu) * rng.standard_t(nu)
        out[i] = e / f.SCALE
        v = omega + (alpha + gamma * (e < 0)) * e**2 + beta * v
    return out


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.returns = synthetic(8000)
        cls.model = f.fit(cls.returns)

    def test_fit_recovers_known_parameters(self):
        _, alpha, gamma, beta, nu = self.model["params"]
        self.assertAlmostEqual(alpha, 0.03, delta=0.02)
        self.assertAlmostEqual(gamma, 0.10, delta=0.04)
        self.assertAlmostEqual(beta, 0.88, delta=0.03)
        self.assertAlmostEqual(nu, 7.0, delta=1.5)

    def test_t_pdf_integrates_to_one_with_requested_sd(self):
        x = np.linspace(-200, 200, 400_001)
        p = f.t_pdf(x, 2.0, 7.0)
        dx = x[1] - x[0]
        self.assertAlmostEqual(p.sum() * dx, 1.0, places=5)
        self.assertAlmostEqual(np.sqrt((p * x**2).sum() * dx), 2.0, places=3)

    def test_constant_volatility_limit_matches_gaussian(self):
        daily = 0.40 / np.sqrt(252) * f.SCALE
        model = {"params": np.array([daily**2, 0, 0, 0, 1e6])}
        (h, total, mean, scale), = f.simulate(model, daily**2, [21], paths=200_000)
        grid = np.linspace(-0.3, 0.3, 13)
        np.testing.assert_allclose(f.density_on(grid, mean, scale, 1e6), density(grid, h), atol=0.03)
        self.assertAlmostEqual(total.std(), 0.40 * np.sqrt(21 / 252), delta=0.002)

    def test_surface_is_a_density(self):
        grid, z, quantiles = f.forecast(self.model, self.returns, paths=10_000)
        self.assertEqual(z.shape, (30, 41))
        self.assertTrue(np.all(z >= 0))
        mass = z.sum(axis=1) * (grid[1] - grid[0])
        self.assertGreater(mass.min(), 0.97)
        self.assertLess(mass.max(), 1.02)
        for q in quantiles.values():
            self.assertTrue(np.all(np.diff(q) > 0))

    def test_backtest_uses_no_future_data(self):
        a = f.backtest(self.returns[:1000], 21, paths=2000)
        changed = self.returns[:1000].copy()
        changed[750 + 11 * 21:] = 0.5        # days after the last complete window
        b = f.backtest(changed, 21, paths=2000)
        self.assertEqual(a, b)

    def test_loader_sorts_and_cleans(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.csv"
            path.write_text('Date,Close/Last\n01/03/2024,"$1,002.50"\n01/02/2024,$1000\n01/04/2024,null\n')
            dates, closes = f.load_prices(path)
        self.assertEqual([str(x) for x in dates], ["2024-01-02", "2024-01-03"])
        np.testing.assert_array_equal(closes, [1000, 1002.5])

    def test_loader_rejects_bad_price(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p.csv"
            path.write_text("Date,Close\n2024-01-02,0\n")
            with self.assertRaises(ValueError):
                f.load_prices(path)


if __name__ == "__main__":
    unittest.main()

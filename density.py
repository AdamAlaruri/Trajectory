"""Density of the log return x - x0 as a function of the horizon in trading days.

Model: x_h - x0 ~ Normal(mu * t, sigma^2 * t), with t = h / 252.
"""

import argparse

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

TRADING_DAYS = 252
HORIZONS = np.arange(5, 64, 2)          # one week to one quarter
RETURNS = np.linspace(-0.45, 0.45, 41)


def density(x, h, sigma=0.40, mu=0.0):
    """Density at log return x, h trading days ahead. sigma and mu are annual."""
    t = np.asarray(h) / TRADING_DAYS
    var = sigma**2 * t
    return np.exp(-((x - mu * t) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)


def plot(sigma=0.40, mu=0.0):
    h, x = np.meshgrid(HORIZONS, RETURNS, indexing="ij")
    return plot_surface(density(x, h, sigma, mu))


def plot_surface(z, horizons=HORIZONS, returns=RETURNS):
    """Draw densities z[i, j] at horizons[i] and log returns[j]."""
    h, x = np.meshgrid(horizons, returns, indexing="ij")

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm",
                         "font.serif": ["cmr10"], "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 10})
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(projection="3d")
    surface = ax.plot_surface(h, x, z, cmap="viridis", rstride=1, cstride=1,
                    edgecolor=(0, 0, 0, 0.2), linewidth=0.3, shade=False)
    surface.set_clip_on(False)          # the zoomed box overhangs the axes rectangle

    # Camera and proportions measured from the original figure.
    ax.set_proj_type("ortho")
    ax.view_init(elev=12.75, azim=-40)
    ax.set_box_aspect((230, 230, 90), zoom=1.15)

    top = z.max()
    ax.set_xlim(horizons[0], horizons[-1])
    ax.set_ylim(returns[0], returns[-1])
    ax.set_zlim(-0.1 * top, 1.1 * top)
    ax.set_xticks(range(10, 61, 10))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter("${x:g}$")
    ax.zaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2, steps=[1, 2, 5, 10]))

    ax.set_xlabel("Trading days ahead", labelpad=8)
    ax.set_ylabel(r"Log return $x - x_0$", labelpad=8)
    ax.set_zlabel("Density")
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("black")
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--sigma", type=float, default=0.40, help="annual volatility")
    p.add_argument("--mu", type=float, default=0.0, help="annual drift of the log price")
    p.add_argument("--out", default="density.pdf", help=".pdf, .png or .svg")
    args = p.parse_args()
    if args.sigma <= 0:
        p.error("--sigma must be positive")
    plot(args.sigma, args.mu).savefig(args.out, dpi=220, bbox_inches="tight", pad_inches=0.3)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

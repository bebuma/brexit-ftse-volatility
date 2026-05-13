"""GARCH volatility analysis pipeline.

Downloads historical prices from Yahoo Finance, computes percentage daily
returns, fits a GARCH(p, q) model with a skew-t innovation distribution, and
produces diagnostic plots plus a Monte Carlo return simulation.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
from arch.univariate.base import ARCHModelResult
from statsmodels.graphics.tsaplots import plot_pacf


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_DIR: Final[Path] = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR: Final[Path] = PROJECT_DIR / "output_garch"

WIDE_FIGSIZE: Final[tuple[int, int]] = (15, 5)
PERCENT_SCALE: Final[float] = 100.0


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class AnalysisStateError(RuntimeError):
    """Raised when a pipeline step is invoked before its prerequisites are met."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GarchConfig:
    """Configuration for a single GARCH analysis run.

    Attributes:
        symbol: Yahoo Finance ticker (e.g. ``"^FTSE"``).
        start_date: First date to include (inclusive).
        end_date: Last date to include (exclusive, per yfinance semantics).
        p: GARCH lag order on past squared residuals.
        q: GARCH lag order on past conditional variances.
        dist: Innovation distribution name accepted by :func:`arch.arch_model`.
        vol: Volatility model name accepted by :func:`arch.arch_model`.
    """

    symbol: str
    start_date: dt.datetime
    end_date: dt.datetime
    p: int = 3
    q: int = 3
    dist: str = "skewt"
    vol: str = "GARCH"


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------


class GarchAnalyzer:
    """Stateful pipeline that downloads prices, fits a GARCH model, and simulates returns.

    The analyzer holds intermediate artifacts (prices, returns, fit result) so
    that downstream plotting helpers can be called repeatedly without redoing
    work. Methods raise :class:`AnalysisStateError` if a prerequisite step has
    not yet been run.
    """

    def __init__(self, config: GarchConfig, output_dir: Path) -> None:
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._prices: pd.DataFrame | None = None
        self._returns: pd.Series | None = None
        self._fit: ARCHModelResult | None = None

    # ----- Data acquisition ------------------------------------------------

    def download_prices(self) -> pd.DataFrame:
        """Fetch historical OHLCV data from Yahoo Finance."""
        self._prices = yf.download(
            self.config.symbol,
            start=self.config.start_date,
            end=self.config.end_date,
            progress=False,
        )
        return self._prices

    @property
    def prices(self) -> pd.DataFrame:
        """Downloaded price frame. Requires :meth:`download_prices` first."""
        if self._prices is None:
            raise AnalysisStateError("Call download_prices() before accessing prices.")
        return self._prices

    @property
    def returns(self) -> pd.Series:
        """Percentage daily returns, computed lazily from closing prices."""
        if self._returns is None:
            close = self.prices["Close"].squeeze()
            self._returns = (PERCENT_SCALE * close.pct_change()).dropna()
        return self._returns

    # ----- Model fitting ---------------------------------------------------

    def fit(self) -> ARCHModelResult:
        """Fit the configured GARCH model to ``returns``."""
        model = arch_model(
            self.returns,
            p=self.config.p,
            q=self.config.q,
            dist=self.config.dist,
            vol=self.config.vol,
        )
        self._fit = model.fit(disp="off")
        return self._fit

    @property
    def fit_result(self) -> ARCHModelResult:
        """Fitted model result. Requires :meth:`fit` first."""
        if self._fit is None:
            raise AnalysisStateError("Call fit() before accessing fit_result.")
        return self._fit

    # ----- Simulation ------------------------------------------------------

    def simulate(self, n_paths: int, n_days: int) -> pd.DataFrame:
        """Generate Monte Carlo return paths from the fitted parameters.

        Args:
            n_paths: Number of independent simulation paths to draw.
            n_days: Length of each simulated path in days.

        Returns:
            DataFrame of shape ``(n_days, n_paths)`` with one path per column.
        """
        if n_paths <= 0 or n_days <= 0:
            raise ValueError("n_paths and n_days must be positive integers.")

        sim_model = arch_model(
            None,
            p=self.config.p,
            q=self.config.q,
            dist=self.config.dist,
            vol=self.config.vol,
        )
        params = self.fit_result.params
        paths = np.column_stack(
            [
                sim_model.simulate(params, n_days)["data"].to_numpy()
                for _ in range(n_paths)
            ]
        )
        return pd.DataFrame(paths)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def _save_fig(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    """Save ``fig`` to ``output_dir/filename`` with tight bounding box."""
    path = output_dir / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_series(
    series: pd.Series | pd.DataFrame,
    title: str,
    output_dir: Path,
    filename: str,
) -> Path:
    """Plot a 1-D time series and save the figure."""
    fig, ax = plt.subplots(figsize=WIDE_FIGSIZE)
    ax.plot(series)
    ax.set_title(title)
    return _save_fig(fig, output_dir, filename)


def plot_pacf_squared(
    returns: pd.Series, output_dir: Path, filename: str
) -> Path:
    """Save the partial autocorrelation plot of squared returns."""
    fig, ax = plt.subplots(figsize=WIDE_FIGSIZE)
    plot_pacf(returns**2, method="ywm", ax=ax)
    return _save_fig(fig, output_dir, filename)


def plot_fit_diagnostics(
    fit_result: ARCHModelResult, output_dir: Path, filename: str
) -> Path:
    """Save the built-in arch diagnostic plot for a fitted GARCH model."""
    fig = fit_result.plot()
    fig.set_size_inches(*WIDE_FIGSIZE)
    return _save_fig(fig, output_dir, filename)


def plot_returns_vs_volatility(
    returns: pd.Series,
    fit_result: ARCHModelResult,
    output_dir: Path,
    filename: str,
) -> Path:
    """Overlay real returns and the GARCH conditional volatility."""
    fig, ax = plt.subplots(figsize=WIDE_FIGSIZE)
    ax.plot(returns, label="Real Returns")
    ax.plot(fit_result.conditional_volatility, label="Conditional Volatility")
    ax.set_title("GARCH Model")
    ax.legend()
    return _save_fig(fig, output_dir, filename)


def plot_simulation_paths(
    sim_df: pd.DataFrame, output_dir: Path, filename: str
) -> Path:
    """Plot every simulated return path on a single axis."""
    fig, ax = plt.subplots(figsize=WIDE_FIGSIZE)
    sim_df.plot(legend=False, ax=ax)
    ax.set_title("GARCH Simulation")
    return _save_fig(fig, output_dir, filename)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def run_analysis(
    config: GarchConfig,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    n_sim_paths: int = 100,
    n_sim_days: int = 1000,
) -> GarchAnalyzer:
    """Run the full GARCH analysis pipeline and write every figure to disk.

    Returns:
        The completed :class:`GarchAnalyzer`, with all intermediate artifacts
        populated for further inspection.
    """
    analyzer = GarchAnalyzer(config, output_dir)

    print("Retrieving data from Yahoo Finance")
    analyzer.download_prices()
    plot_series(analyzer.prices["Close"], "Close", output_dir, "ftse_close.png")

    print("Calculating returns")
    returns = analyzer.returns
    plot_series(returns, "Returns", output_dir, "returns.png")
    plot_series(returns**2, "Squared Returns", output_dir, "returns2.png")

    print("Generating PACF plot")
    plot_pacf_squared(returns, output_dir, "pacf.png")

    print("Fitting GARCH model")
    analyzer.fit()
    plot_fit_diagnostics(analyzer.fit_result, output_dir, "garch_results.png")
    plot_returns_vs_volatility(
        returns, analyzer.fit_result, output_dir, "garch_plot.png"
    )

    print("Simulating GARCH returns")
    sim_df = analyzer.simulate(n_paths=n_sim_paths, n_days=n_sim_days)
    plot_simulation_paths(sim_df, output_dir, f"simu_{n_sim_paths}.png")

    print("Done with GARCH analysis!")
    return analyzer


def main() -> int:
    """Default entry point: FTSE 100, 2000-01-01 through 2022-12-31, GARCH(3, 3)."""
    config = GarchConfig(
        symbol="^FTSE",
        start_date=dt.datetime(2000, 1, 1),
        end_date=dt.datetime(2022, 12, 31),
        p=3,
        q=3,
    )
    run_analysis(config, DEFAULT_OUTPUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

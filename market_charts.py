"""Brexit / FTSE graphical analysis pipeline.

Loads equity index, LIBOR rate, REER, and Google Trends data, computes
volatilities, and renders annotated time-series charts that mark Brexit
announcement dates.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Mapping, Sequence

import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_DIR: Final[Path] = Path(__file__).resolve().parent
RAW_DATA_DIR: Final[Path] = PROJECT_DIR / "raw_data"
OUTPUT_DIR: Final[Path] = PROJECT_DIR / "output_charts"

WIDE_FIGSIZE: Final[tuple[int, int]] = (15, 5)
ANNOUNCE_LINE_KW: Final[Mapping[str, object]] = {
    "color": "red",
    "ls": "dotted",
}

LIBOR_TENORS: Final[Mapping[str, str]] = {
    "ON": "LIBORUSDON.csv",
    "1M": "LIBORUSD1M.csv",
    "3M": "LIBORUSD3M.csv",
    "6M": "LIBORUSD6M.csv",
    "12M": "LIBORUSD12M.csv",
}
LIBOR_COLORS: Final[Mapping[str, str]] = {
    "ON": "blue",
    "1M": "green",
    "3M": "pink",
    "6M": "yellow",
    "12M": "grey",
}

EQUITY_TICKERS: Final[Mapping[str, str]] = {
    "ftse": "^FTSE",
    "s&p": "^GSPC",
    "euro": "^STOXX50E",
}
EQUITY_DISPLAY_NAMES: Final[Mapping[str, str]] = {
    "ftse": "FTSE 100",
    "s&p": "S&P 500",
    "euro": "EuroStoxx 50",
}

ANALYSIS_START_YEAR: Final[int] = 2016
ANALYSIS_END_YEAR: Final[int] = 2021  # inclusive
LIBOR_FILE_YEARS: Final[range] = range(2016, 2022)


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

# Each labelled series ships its DataFrame and a colour for plotting.
LabelledSeries = Mapping[str, tuple[pd.DataFrame, str]]


@dataclass(frozen=True, slots=True)
class TwoPanelLabels:
    """Display labels for the two stacked panels of a multi-panel chart."""

    suptitle: str
    top: str
    bottom: str


# ---------------------------------------------------------------------------
# Data loading & shaping
# ---------------------------------------------------------------------------


class DataProcessor:
    """Loads raw market data files and performs simple shaping operations."""

    def __init__(self, raw_data_dir: Path) -> None:
        self.raw_data_dir = Path(raw_data_dir)

    def load(self, file_name: str) -> pd.DataFrame:
        """Load a raw CSV/XLSX file and return it sorted ascending by ``Date``.

        Supports two on-disk schemas:
          * a ``Date`` column directly parseable by ``pd.to_datetime``;
          * a ``Month`` column in ``YYYY-MM`` format, snapped to month-end.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file extension is unsupported or the schema is
                missing both ``Date`` and ``Month`` columns.
        """
        path = self.raw_data_dir / file_name
        if not path.exists():
            raise FileNotFoundError(path)

        suffix = path.suffix.lower()
        if suffix == ".csv":
            df = pd.read_csv(path)
        elif suffix == ".xlsx":
            df = pd.read_excel(path)
        else:
            raise ValueError(
                f"Unsupported file type {suffix!r}; expected .csv or .xlsx."
            )

        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
        elif "Month" in df.columns:
            df["Date"] = pd.to_datetime(df["Month"], format="%Y-%m") + pd.offsets.MonthEnd(0)
            df = df.drop(columns=["Month"])
        else:
            raise ValueError(
                f"{file_name!r} has neither a 'Date' nor a 'Month' column."
            )

        return df.sort_values("Date").reset_index(drop=True)

    def load_multi_year(
        self,
        stem_with_suffix: str,
        years: Sequence[int] = LIBOR_FILE_YEARS,
    ) -> pd.DataFrame:
        """Concatenate yearly slices (e.g. ``LIBORUSD1M-2016.csv``) into one frame.

        ``Close`` values containing a trailing ``"%"`` are stripped and cast
        to ``float``.
        """
        stem, suffix = Path(stem_with_suffix).stem, Path(stem_with_suffix).suffix
        frames = [self.load(f"{stem}-{year}{suffix}") for year in years]
        df = (
            pd.concat(frames, ignore_index=True)
            .sort_values("Date")
            .reset_index(drop=True)
        )
        df["Close"] = df["Close"].astype(str).str.rstrip("%").astype(float)
        return df


def add_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``vol`` column of percentage returns."""
    out = df.copy()
    out["vol"] = out["Close"].pct_change() * 100
    return out


def slice_by_year(
    df: pd.DataFrame,
    start_year: int,
    end_year: int | None = None,
) -> pd.DataFrame:
    """Return rows whose ``Date`` falls in ``[start_year-01-01, end_year-12-31]``.

    If ``end_year`` is omitted, slices a single year.
    """
    end_year = start_year if end_year is None else end_year
    lower = pd.Timestamp(start_year, 1, 1)
    upper = pd.Timestamp(end_year, 12, 31)
    mask = (df["Date"] >= lower) & (df["Date"] <= upper)
    return df.loc[mask].copy()


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _save(fig: plt.Figure, output_dir: Path, name: str) -> Path:
    """Save ``fig`` to ``output_dir/name.png`` with a tight bounding box."""
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / (name if Path(name).suffix else f"{name}.png")
    fig.savefig(target, bbox_inches="tight")
    plt.close(fig)
    return target


def _mark_announcements(ax: plt.Axes, df_announce: pd.DataFrame) -> None:
    """Draw a vertical line on ``ax`` at every announcement ``Date``."""
    for xc in df_announce["Date"]:
        ax.axvline(x=xc, **ANNOUNCE_LINE_KW)


def plot_single_or_grouped(
    line_input: pd.DataFrame | LabelledSeries,
    df_announce: pd.DataFrame,
    *,
    col_name: str,
    title: str,
    output_dir: Path,
    name: str,
) -> Path:
    """Plot one DataFrame or a labelled group of them on a single axis."""
    fig, ax = plt.subplots(figsize=WIDE_FIGSIZE)
    if isinstance(line_input, Mapping):
        for label, (df, color) in line_input.items():
            ax.plot(df["Date"], df[col_name], label=label, color=color)
        ax.legend()
    else:
        ax.plot(line_input["Date"], line_input[col_name])
    _mark_announcements(ax, df_announce)
    ax.set_title(title)
    return _save(fig, output_dir, name)


def _annotate_panel(ax: plt.Axes, text: str, *, x_pos: float = 0.05) -> None:
    """Place a small inset title on a panel, mimicking the original style."""
    ax.set_title(text, y=1.0, pad=-14, position=(x_pos, 0.6))


def plot_two_panel_grouped(
    top: LabelledSeries,
    bottom: LabelledSeries,
    df_announce: pd.DataFrame,
    *,
    top_col: str,
    bottom_col: str,
    labels: TwoPanelLabels,
    output_dir: Path,
    name: str,
    bottom_inset_x: float = 0.05,
) -> Path:
    """Two stacked panels, each plotting a labelled group of series."""
    fig, axes = plt.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0)

    for label, (df, color) in top.items():
        axes[0].plot(df["Date"], df[top_col], label=label, color=color)
    for label, (df, color) in bottom.items():
        axes[1].plot(df["Date"], df[bottom_col], label=label, color=color)
    axes[1].legend()

    for ax in axes:
        _mark_announcements(ax, df_announce)

    fig.set_size_inches(*WIDE_FIGSIZE)
    fig.suptitle(labels.suptitle)
    _annotate_panel(axes[0], labels.top)
    _annotate_panel(axes[1], labels.bottom, x_pos=bottom_inset_x)
    return _save(fig, output_dir, name)


def plot_two_panel_single(
    df: pd.DataFrame,
    df_vol: pd.DataFrame,
    df_announce: pd.DataFrame,
    *,
    labels: TwoPanelLabels,
    output_dir: Path,
    name: str,
    top_baseline: float | None = None,
    bottom_baseline: float | None = None,
) -> Path:
    """Two stacked panels, each plotting a single series (level + vol/returns)."""
    fig, axes = plt.subplots(2, 1, sharex=True)
    fig.subplots_adjust(hspace=0)
    axes[0].plot(df["Date"], df["Close"])
    axes[1].plot(df_vol["Date"], df_vol["vol"])

    for ax in axes:
        _mark_announcements(ax, df_announce)
    if top_baseline is not None:
        axes[0].axhline(top_baseline, color="lightgrey", zorder=1)
    if bottom_baseline is not None:
        axes[1].axhline(bottom_baseline, color="lightgrey", zorder=1)

    fig.set_size_inches(*WIDE_FIGSIZE)
    fig.suptitle(labels.suptitle)
    _annotate_panel(axes[0], labels.top)
    _annotate_panel(axes[1], labels.bottom)
    return _save(fig, output_dir, name)


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------


def _download_equities(start: dt.datetime, end: dt.datetime) -> dict[str, pd.DataFrame]:
    """Fetch every configured equity index and reset its index to a column."""
    return {
        key: yf.download(symbol, start=start, end=end, progress=False).reset_index()
        for key, symbol in EQUITY_TICKERS.items()
    }


def _load_all_libor(processor: DataProcessor) -> dict[str, pd.DataFrame]:
    """Load every configured LIBOR tenor."""
    return {
        tenor: processor.load_multi_year(filename)
        for tenor, filename in LIBOR_TENORS.items()
    }


def _build_labelled_series(
    frames: Mapping[str, pd.DataFrame],
    colors: Mapping[str, str],
    year: int,
) -> LabelledSeries:
    """Slice each frame to ``year`` and pair it with its display colour."""
    return {
        label: (slice_by_year(df, year), colors[label])
        for label, df in frames.items()
    }


def _yearly_equity_plots(
    equities: Mapping[str, pd.DataFrame],
    equities_vol: Mapping[str, pd.DataFrame],
    announcements: pd.DataFrame,
    year: int,
    output_dir: Path,
) -> None:
    """Render the level / returns two-panel chart for every equity index."""
    announce_year = slice_by_year(announcements, year)
    for key, df in equities.items():
        df_vol = equities_vol[key]
        labels = TwoPanelLabels(
            suptitle=f"{EQUITY_DISPLAY_NAMES[key]} Index during {year}",
            top="Index",
            bottom="Returns",
        )
        plot_two_panel_single(
            slice_by_year(df, year),
            slice_by_year(df_vol, year),
            announce_year,
            labels=labels,
            output_dir=output_dir,
            name=f"{key}_{year}",
            bottom_baseline=0,
        )


def _yearly_libor_plot(
    libor: Mapping[str, pd.DataFrame],
    libor_vol: Mapping[str, pd.DataFrame],
    announcements: pd.DataFrame,
    year: int,
    output_dir: Path,
) -> None:
    """Render the LIBOR rates / changes two-panel chart for a single year."""
    rates_by_year = _build_labelled_series(libor, LIBOR_COLORS, year)
    vol_by_year = _build_labelled_series(libor_vol, LIBOR_COLORS, year)
    labels = TwoPanelLabels(
        suptitle=f"LIBOR during {year}", top="Rates", bottom="Changes"
    )
    # Year 2017's bottom-panel inset needed manual nudging in the original.
    bottom_inset_x = 0.12 if year == 2017 else 0.05
    plot_two_panel_grouped(
        rates_by_year,
        vol_by_year,
        slice_by_year(announcements, year),
        top_col="Close",
        bottom_col="vol",
        labels=labels,
        output_dir=output_dir,
        name=f"libor_vol_{year}",
        bottom_inset_x=bottom_inset_x,
    )


def run(
    raw_data_dir: Path = RAW_DATA_DIR,
    output_dir: Path = OUTPUT_DIR,
    *,
    start_year: int = ANALYSIS_START_YEAR,
    end_year: int = ANALYSIS_END_YEAR,
) -> None:
    """Run the full graphical-analysis pipeline.

    Args:
        raw_data_dir: Directory holding the ``raw_data`` CSV/XLSX files.
        output_dir: Directory to write generated charts into.
        start_year: First analysis year (inclusive).
        end_year: Last analysis year (inclusive).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    processor = DataProcessor(raw_data_dir)

    equities = _download_equities(
        dt.datetime(start_year, 1, 1), dt.datetime(end_year + 1, 12, 31)
    )
    libor = _load_all_libor(processor)
    reer = processor.load("REER.xlsx")
    google = processor.load("google-search.csv")
    announcements = processor.load("announcement.xlsx")

    equities_vol = {key: add_volatility(df) for key, df in equities.items()}
    libor_vol = {tenor: add_volatility(df) for tenor, df in libor.items()}
    reer_vol = add_volatility(reer)

    # Per-year equity and LIBOR plots. The original loop stopped at 2020
    # inclusive (range(2016, 2021)); preserve that here.
    for year in range(start_year, end_year):
        _yearly_equity_plots(equities, equities_vol, announcements, year, output_dir)
        print(f"Finished generating equity market in {year}")
        _yearly_libor_plot(libor, libor_vol, announcements, year, output_dir)
        print(f"Finished generating libor rate volatility in {year}")

    # Cross-period charts (REER index/changes and Google Trends).
    announce_all = slice_by_year(announcements, start_year, end_year)
    plot_two_panel_single(
        slice_by_year(reer, start_year, end_year),
        slice_by_year(reer_vol, start_year, end_year),
        announce_all,
        labels=TwoPanelLabels(
            suptitle="GBP REER from 2016 to 2021",
            top="Index",
            bottom="Changes",
        ),
        output_dir=output_dir,
        name="reer_vol_all",
        top_baseline=100,
        bottom_baseline=0,
    )
    print("Finished generating REER")

    plot_single_or_grouped(
        slice_by_year(google, start_year, end_year),
        announce_all,
        col_name="Value",
        title="Google search 'BREXIT'",
        output_dir=output_dir,
        name="google_value_all",
    )
    print("Finished generating google search volume\n")
    print("Finished generating all graphs!")


def main() -> int:
    """Default entry point."""
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

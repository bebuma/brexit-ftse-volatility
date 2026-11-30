"""Reproduce the fixed June 2016 FTSE 100 event study from bundled closes."""

import argparse
import csv
from datetime import date, datetime
from math import expm1, isfinite, log, sqrt
from pathlib import Path
from statistics import linear_regression, stdev


DATA = Path(__file__).resolve().parent / "raw_data"
BASELINE = date(2016, 6, 23)
EVENT = date(2016, 6, 24)
HORIZONS = (1, 2, 5)
FIT_SESSIONS = 100
FIT_GAP = 5
VOL_SESSIONS = 20


def load_closes(path, *date_formats):
    """Read positive, finite closes keyed by unique session dates."""
    closes = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"Date", "Close"}.issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} must contain Date and Close columns")
        for row in reader:
            raw_date = (row["Date"] or "").strip()
            for date_format in date_formats:
                try:
                    session = datetime.strptime(raw_date, date_format).date()
                    break
                except ValueError:
                    continue
            else:
                raise ValueError(f"{path.name}:{reader.line_num} has an invalid date")

            try:
                close = float((row["Close"] or "").strip())
            except ValueError as exc:
                raise ValueError(f"{path.name}:{reader.line_num} has an invalid close") from exc
            if not isfinite(close) or close <= 0:
                raise ValueError(f"{path.name}:{reader.line_num} has a nonpositive or nonfinite close")
            if session in closes:
                raise ValueError(f"{path.name} has a duplicate close on {session}")
            closes[session] = close
    if not closes:
        raise ValueError(f"{path.name} contains no closes")
    return closes


def log_returns(closes, sessions):
    return [log(closes[day] / closes[previous]) for previous, day in zip(sessions, sessions[1:])]


def event_windows(series):
    """Compare raw and model-adjusted returns on shared close-to-close intervals."""
    sessions = sorted(set.intersection(*(set(closes) for closes in series.values())))
    if BASELINE not in sessions or EVENT not in sessions:
        raise ValueError("All three series must contain the 23 and 24 June closes")
    baseline_index = sessions.index(BASELINE)
    event_sessions = sessions[baseline_index + 1 : baseline_index + 1 + max(HORIZONS)]
    uk_event_sessions = sorted(day for day in series["FTSE 100"] if day > BASELINE)[: max(HORIZONS)]
    if len(event_sessions) != max(HORIZONS) or event_sessions != uk_event_sessions or event_sessions[0] != EVENT:
        raise ValueError("Every benchmark must cover the first five FTSE sessions after 23 June")

    # Returns are indexed by the earlier close in each pair. The return at
    # baseline_index is therefore the 23-to-24 June move.
    fit_stop = baseline_index - FIT_GAP
    fit_start = fit_stop - FIT_SESSIONS
    if fit_start < 0:
        raise ValueError("Insufficient shared pre-event history for the market model")
    fit = slice(fit_start, fit_stop)
    returns = {name: log_returns(closes, sessions) for name, closes in series.items()}
    target = returns["FTSE 100"]
    benchmarks = {name: values for name, values in returns.items() if name != "FTSE 100"}
    models = {name: linear_regression(values[fit], target[fit]) for name, values in benchmarks.items()}

    rows = []
    for horizon in HORIZONS:
        window = slice(baseline_index, baseline_index + horizon)
        cumulative = {name: expm1(sum(values[window])) for name, values in returns.items()}
        adjusted = {}
        actual_ftse = sum(target[window])
        for name, model in models.items():
            expected_ftse = horizon * model.intercept + model.slope * sum(benchmarks[name][window])
            adjusted[name] = expm1(actual_ftse - expected_ftse)
        rows.append((horizon, event_sessions[horizon - 1], cumulative, adjusted))
    return rows, sessions[fit_start + 1], sessions[fit_stop], [BASELINE, *event_sessions]


def realised_volatility(closes):
    """Compare equal 20-session FTSE windows before and after the result."""
    sessions = sorted(closes)
    boundary = sessions.index(BASELINE)
    if boundary < VOL_SESSIONS or len(sessions) - boundary - 1 < VOL_SESSIONS:
        raise ValueError("Insufficient FTSE history for the 20-session volatility comparison")
    returns = log_returns(closes, sessions)
    pre = returns[boundary - VOL_SESSIONS : boundary]
    post = returns[boundary : boundary + VOL_SESSIONS]
    return stdev(pre) * sqrt(252), stdev(post) * sqrt(252), sessions[boundary + VOL_SESSIONS]


def save_chart(series, sessions, destination):
    import matplotlib.pyplot as plt

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    colors = ("#1B526C", "#AF5936", "#526280")
    for (name, closes), color in zip(series.items(), colors):
        indexed = [100 * closes[day] / closes[BASELINE] for day in sessions]
        ax.plot(range(len(sessions)), indexed, label=name, color=color, linewidth=2.4, marker="o")
    ax.axhline(100, color="#485567", linewidth=0.8, linestyle="--")
    ax.set_xticks(range(len(sessions)), [day.strftime("%d %b") for day in sessions])
    ax.set_ylabel("Index close (23 June = 100)")
    ax.set_xlabel("June 2016 trading sessions")
    ax.set_title("Equity indices after the UK referendum result", loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart", type=Path, help="save a rebased-price PNG (requires matplotlib)")
    args = parser.parse_args()
    series = {
        "FTSE 100": load_closes(DATA / "FTSE100.csv", "%d-%b-%y"),
        "EURO STOXX 50": load_closes(DATA / "eurostoxx50.csv", "%m/%d/%Y", "%m/%d/%y"),
        "S&P 500": load_closes(DATA / "S&P500.csv", "%m/%d/%Y", "%m/%d/%y"),
    }
    rows, fit_start, fit_end, sessions = event_windows(series)
    print(f"Baseline close: {BASELINE}. Market-model returns: {fit_start} to {fit_end} ({FIT_SESSIONS} observations).")
    print("| Sessions | End date | FTSE 100 | EURO STOXX 50 | S&P 500 | FTSE adj. vs Europe | FTSE adj. vs US |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for horizon, day, cumulative, adjusted in rows:
        percentages = " | ".join(f"{value:+.2%}" for value in (*cumulative.values(), *adjusted.values()))
        print(f"| {horizon} | {day} | {percentages} |")
    pre, post, end = realised_volatility(series["FTSE 100"])
    print(f"FTSE 20-session realised volatility (annualised): {pre:.2%} before, {post:.2%} after (through {end}).")
    if args.chart:
        save_chart(series, sessions, args.chart)


if __name__ == "__main__":
    main()

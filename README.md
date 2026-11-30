# FTSE 100 volatility around the Brexit referendum

<!--
# Change Log
- 2026-11-30: Added the June 2016 event summary, chart, and reproduction steps.
-->

The FTSE 100 closed **3.15% lower** on 24 June 2016, the day the referendum result was declared. By 27 June it was **5.62% below** its 23 June close. It recovered to **2.62% above** that baseline on 30 June. These are cumulative changes in the index price from the referendum-day close. [UK Electoral Commission report](https://www.electoralcommission.org.uk/research-reports-and-data/our-reports-and-data-past-elections-and-referendums/report-23-june-2016-referendum-uks-membership-european-union)

![FTSE 100 index and daily returns during 2016, with dates from the project's Brexit announcements file marked as red lines.](output_graph/ftse_2016.png)

## Reproduce the event figures

From the repository root, run this Python 3 snippet using the [FTSE 100 closing prices included in the repo](raw_data/FTSE100.csv). It uses the standard library and runs offline.

```sh
python3 - <<'PY'
import csv

with open("raw_data/FTSE100.csv", newline="") as source:
    closes = {row["Date"]: float(row["Close"]) for row in csv.DictReader(source)}

baseline = closes["23-Jun-16"]
for day in ("24-Jun-16", "27-Jun-16", "30-Jun-16"):
    print(f"{day}: {closes[day] / baseline - 1:+.2%}")
PY
```

## Explore the volatility analysis

- [`graph_analysis.py`](graph_analysis.py) adds daily returns to market series and plots them around dates in the project’s announcements file. The checked-in chart above shows the FTSE 100 in 2016.
- [`garch_analysis.py`](garch_analysis.py) fits a GARCH(3,3) model with skewed Student-t innovations to daily FTSE 100 returns. It produces [conditional volatility and return plots](output_garch/garch_plot.png), diagnostics, and simulated return paths.

To rerun the full pipelines with live historical downloads, install the dependencies and run the scripts from the repository root. Their outputs go to `output_graph/` and `output_garch/`.

```sh
python3 -m pip install pandas numpy yfinance matplotlib arch statsmodels openpyxl
python3 graph_analysis.py
python3 garch_analysis.py
```

The event window describes how the index moved around the referendum. Estimating the referendum’s effect would require a benchmark and a method for separating the event from other market moves. The GARCH output illustrates fitted volatility over the sample. Forecast performance would need a separate out-of-sample evaluation.

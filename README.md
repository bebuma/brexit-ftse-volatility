# FTSE 100 volatility around the Brexit referendum

<!--
# Change Log
- 2026-11-30: Renamed `graph_analysis.py` to `market_charts.py` and aligned the chart output directory.
- 2026-11-30: Added an offline event study with two benchmarks, three horizons, and a realised-volatility comparison.
- 2026-11-30: Added the June 2016 event summary, chart, and reproduction steps.
-->

The FTSE 100 closed **3.15% lower** on 24 June 2016, the day the UK referendum result was declared. By the fifth session it had recovered to **2.62% above** its 23 June close. Over the 20 sessions starting on result day, FTSE realised volatility was **25.17% annualised**, up from **18.27%** in the preceding 20 sessions. [UK Electoral Commission report](https://www.electoralcommission.org.uk/research-reports-and-data/our-reports-and-data-past-elections-and-referendums/report-23-june-2016-referendum-uks-membership-european-union)

![FTSE 100, EURO STOXX 50, and S&P 500 closes from 23 to 30 June 2016, each indexed to 100 at the 23 June close.](output_charts/brexit_event_window.png)

## What changes with the benchmark?

All returns are cumulative from the 23 June close. The last two columns show the FTSE's return relative to the return implied by a market model fitted separately for each benchmark.

| Sessions | End date | FTSE 100 | EURO STOXX 50 | S&P 500 | FTSE adjusted vs Europe | FTSE adjusted vs US |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 24 Jun 2016 | −3.15% | −8.62% | −3.59% | +3.10% | +0.20% |
| 2 | 27 Jun 2016 | −5.62% | −11.21% | −5.34% | +2.45% | −0.65% |
| 5 | 30 Jun 2016 | +2.62% | −5.70% | −0.68% | +6.60% | +3.61% |

At the second close, the adjusted FTSE return was **positive using Europe** and **negative using the US**. By the fifth close, it was positive under both models. The benchmark and the event horizon both affect the interpretation.

## Method and limits

- **Event and estimation windows.** Set 24 June as the first event session and use the 23 June close as the baseline. Align the three indices on shared closing dates. Fit each model on 100 pre-event log returns ending 16 June, with the five returns ending immediately before the event excluded. Use the fitted intercept and slope to estimate expected FTSE log returns over each event window. Sum the observed-minus-expected log returns and convert back to a relative percentage. [MacKinlay, *Event Studies in Economics and Finance*](https://www.bu.edu/econ/files/2011/01/MacKinlay-1996-Event-Studies-in-Economics-and-Finance.pdf)
- **Volatility comparison.** Use the FTSE's own trading calendar. Compare the 20 daily returns through 23 June with the 20 returns from 24 June through 21 July. Multiply the sample standard deviation of log returns by the square root of 252.
- **Interpretation.** All three indices were exposed to the news. Closes occur at different local times, and returns are in each index's local currency. Treat the model-adjusted returns as descriptive comparisons. Estimating a causal effect would require a defensible control and a design that accounts for other market moves.

## Reproduce offline

Run the event study from the repository root with Python 3.10 or newer. The figures use the bundled [FTSE 100](raw_data/FTSE100.csv), [EURO STOXX 50](raw_data/eurostoxx50.csv), and [S&P 500](raw_data/S%26P500.csv) closes. The CSVs contain dates and closes without vendor metadata.

```sh
python3 event_study.py
python3 -m unittest test_event_study
```

The calculations and tests use only the Python standard library. With Matplotlib installed, regenerate the chart with:

```sh
python3 event_study.py --chart output_charts/brexit_event_window.png
```

## Explore the volatility analysis

- [`market_charts.py`](market_charts.py) adds daily returns to market series and plots them around dates in the project’s announcements file. See the [full-year FTSE chart](output_charts/ftse_2016.png) for the wider 2016 context.
- [`garch_analysis.py`](garch_analysis.py) fits a GARCH(3,3) model with skewed Student-t innovations to daily FTSE 100 returns. It produces [conditional volatility and return plots](output_garch/garch_plot.png), diagnostics, and simulated return paths.

To rerun the full pipelines with live historical downloads, install the dependencies and run the scripts from the repository root. Their outputs go to `output_charts/` and `output_garch/`.

```sh
python3 -m pip install pandas numpy yfinance matplotlib arch statsmodels openpyxl
python3 market_charts.py
python3 garch_analysis.py
```

The GARCH output illustrates fitted volatility over the sample. Forecast performance would need a separate out-of-sample evaluation.

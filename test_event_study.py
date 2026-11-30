from datetime import date
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from event_study import BASELINE, DATA, event_windows, load_closes, realised_volatility


class EventStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.series = {
            "FTSE 100": load_closes(DATA / "FTSE100.csv", "%d-%b-%y"),
            "EURO STOXX 50": load_closes(DATA / "eurostoxx50.csv", "%m/%d/%Y", "%m/%d/%y"),
            "S&P 500": load_closes(DATA / "S&P500.csv", "%m/%d/%Y", "%m/%d/%y"),
        }

    def test_horizons_and_benchmark_sensitivity(self):
        rows, fit_start, fit_end, chart_days = event_windows(self.series)
        self.assertEqual([row[1] for row in rows], [date(2016, 6, day) for day in (24, 27, 30)])
        self.assertEqual((fit_start, fit_end), (date(2016, 1, 22), date(2016, 6, 16)))
        self.assertEqual(chart_days[0], BASELINE)
        ftse = self.series["FTSE 100"]
        for _, day, actual, _ in rows:
            self.assertAlmostEqual(actual["FTSE 100"], ftse[day] / ftse[BASELINE] - 1)
        self.assertGreater(rows[1][3]["EURO STOXX 50"], 0)
        self.assertLess(rows[1][3]["S&P 500"], 0)

    def test_fit_excludes_the_gap_and_event_closes(self):
        from event_study import linear_regression

        with patch("event_study.linear_regression", wraps=linear_regression) as fit:
            event_windows(self.series)
            original_inputs = fit.call_args_list.copy()
            fit.reset_mock()
            ftse = dict(self.series["FTSE 100"])
            for day in (date(2016, 6, 20), date(2016, 6, 27)):
                ftse[day] *= 1.5
            event_windows({**self.series, "FTSE 100": ftse})
            self.assertEqual(fit.call_args_list, original_inputs)
            self.assertTrue(all(len(call.args[0]) == 100 for call in original_inputs))

    def test_missing_benchmark_close_cannot_shift_a_horizon(self):
        benchmark = dict(self.series["S&P 500"])
        del benchmark[date(2016, 6, 27)]
        with self.assertRaisesRegex(ValueError, "first five FTSE sessions"):
            event_windows({**self.series, "S&P 500": benchmark})

    def test_invalid_inputs_are_rejected(self):
        for data, message in [
            ("Date,Close\n2016-06-23,6338.10\n2016-06-23,6338.10\n", "duplicate"),
            ("Date,Close\n2016-06-23,nan\n", "nonfinite"),
            ("Date,Close\n2016-06-23,0\n", "nonpositive"),
        ]:
            with self.subTest(message=message):
                with patch.object(Path, "open", return_value=StringIO(data)):
                    with self.assertRaisesRegex(ValueError, message):
                        load_closes(Path("fixture.csv"), "%Y-%m-%d")

    def test_volatility_windows_are_reproducible(self):
        pre, post, through = realised_volatility(self.series["FTSE 100"])
        self.assertEqual(through, date(2016, 7, 21))
        self.assertEqual(f"{pre:.2%}", "18.27%")
        self.assertEqual(f"{post:.2%}", "25.17%")


if __name__ == "__main__":
    unittest.main()

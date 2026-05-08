import unittest
from pathlib import Path

import pandas as pd

import evaluate_daily_screener as evaluator


class EvaluateDailyScreenerTests(unittest.TestCase):
    def test_select_latest_run_refs_keeps_latest_per_date(self):
        run_refs = [
            evaluator.RunRef("2026-03-10", "20260311_090000", Path("/tmp/a")),
            evaluator.RunRef("2026-03-10", "20260311_120000", Path("/tmp/b")),
            evaluator.RunRef("2026-03-11", "20260312_080000", Path("/tmp/c")),
        ]

        selected = evaluator.select_latest_run_refs(run_refs)

        self.assertEqual(len(selected), 2)
        self.assertEqual(selected[0].run_timestamp, "20260311_120000")
        self.assertEqual(selected[1].run_timestamp, "20260312_080000")

    def test_evaluate_horizon_next_open_uses_same_day_close_for_one_day(self):
        frame = pd.DataFrame(
            {
                "open": [10.0, 11.0, 12.0, 15.0],
                "high": [11.0, 13.0, 16.0, 16.0],
                "low": [9.0, 10.0, 11.0, 13.0],
                "close": [10.0, 12.0, 15.0, 14.0],
            },
            index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"]),
        )

        one_day = evaluator.evaluate_horizon(frame, "2026-01-01", 1, "next_open")
        two_day = evaluator.evaluate_horizon(frame, "2026-01-01", 2, "next_open")

        self.assertAlmostEqual(one_day["entry_price"], 11.0)
        self.assertAlmostEqual(one_day["exit_price"], 12.0)
        self.assertAlmostEqual(one_day["return_pct"], 9.0909, places=3)
        self.assertAlmostEqual(two_day["exit_price"], 15.0)
        self.assertAlmostEqual(two_day["return_pct"], 36.3636, places=3)
        self.assertAlmostEqual(two_day["mfe_pct"], 45.4545, places=3)
        self.assertAlmostEqual(two_day["mae_pct"], -9.0909, places=3)

    def test_simulate_trade_plan_hits_target(self):
        frame = pd.DataFrame(
            {
                "open": [10.0, 11.0, 11.5, 12.0],
                "high": [10.2, 12.1, 13.4, 13.5],
                "low": [9.8, 10.8, 11.2, 11.8],
                "close": [10.0, 11.9, 13.2, 13.1],
            },
            index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"]),
        )

        result = evaluator.simulate_trade_plan(
            frame=frame,
            signal_date="2026-01-01",
            horizon=3,
            entry_zone_low=10.8,
            entry_zone_high=11.2,
            stop_loss=10.0,
            profit_target=13.0,
        )

        self.assertEqual(result["trade_status"], "closed")
        self.assertEqual(result["exit_reason"], "target")
        self.assertAlmostEqual(result["entry_fill_price"], 11.0)
        self.assertAlmostEqual(result["exit_price"], 13.0)

    def test_simulate_trade_plan_skips_untriggered_trade(self):
        frame = pd.DataFrame(
            {
                "open": [10.0, 12.0, 12.5],
                "high": [10.1, 12.4, 12.8],
                "low": [9.9, 11.9, 12.2],
                "close": [10.0, 12.2, 12.6],
            },
            index=pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"]),
        )

        result = evaluator.simulate_trade_plan(
            frame=frame,
            signal_date="2026-01-01",
            horizon=2,
            entry_zone_low=10.5,
            entry_zone_high=11.0,
            stop_loss=9.8,
            profit_target=12.5,
        )

        self.assertEqual(result["trade_status"], "not_triggered")

    def test_simulate_trade_plan_invalidates_gap_below_stop(self):
        frame = pd.DataFrame(
            {
                "open": [10.0, 8.0],
                "high": [10.2, 8.5],
                "low": [9.8, 7.5],
                "close": [10.0, 8.2],
            },
            index=pd.to_datetime(["2026-01-01", "2026-01-02"]),
        )

        result = evaluator.simulate_trade_plan(
            frame=frame,
            signal_date="2026-01-01",
            horizon=1,
            entry_zone_low=10.8,
            entry_zone_high=11.2,
            stop_loss=10.0,
            profit_target=13.0,
        )

        self.assertEqual(result["trade_status"], "invalidated_before_entry")
        self.assertFalse(result["trade_triggered"])
        self.assertIsNone(result["entry_fill_price"])


if __name__ == "__main__":
    unittest.main()

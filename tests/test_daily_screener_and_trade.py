import unittest
from pathlib import Path
import json

import pandas as pd

import daily_screener_and_trade as screener
from tradingagents.llm_clients.validators import validate_model


class DailyScreenerRefactorTests(unittest.TestCase):
    def test_tv_symbol_to_yf_normalizes_share_class_tickers(self):
        self.assertEqual(screener.tv_symbol_to_yf("NASDAQ:BRK.A"), "BRK-A")

    def test_most_recent_trading_day_skips_weekend(self):
        self.assertEqual(
            screener.most_recent_trading_day(pd.Timestamp("2026-03-09").date()).isoformat(),
            "2026-03-06",
        )

    def test_build_default_config_uses_latest_anthropic_models_with_thinking(self):
        config = screener.build_default_config()

        self.assertEqual(config["llm_provider"], "anthropic")
        self.assertEqual(config["deep_think_llm"], "claude-opus-4-6")
        self.assertEqual(config["quick_think_llm"], "claude-sonnet-4-6")
        self.assertEqual(config["anthropic_max_tokens"], 16000)
        self.assertEqual(
            config["anthropic_thinking"],
            {"type": "enabled", "budget_tokens": 10000},
        )

    def test_validate_model_accepts_new_requested_models(self):
        self.assertTrue(validate_model("openai", "gpt-5.4"))
        self.assertTrue(validate_model("anthropic", "claude-opus-4-6"))
        self.assertTrue(validate_model("anthropic", "claude-sonnet-4-6"))
        self.assertTrue(validate_model("xai", "grok-4.20-beta"))
        self.assertTrue(validate_model("xai", "grok-4.20-multi-agent-beta-latest"))

    def test_rank_candidates_adds_scores_and_trade_plan(self):
        screened = pd.DataFrame(
            [
                {
                    "ticker": "NASDAQ:AAA",
                    "symbol": "AAA",
                    "name": "AAA Corp",
                    "close": 100.0,
                    "volume": 2_500_000,
                    "market_cap_basic": 4_000_000_000,
                    "change": 5.0,
                    "RSI": 64.0,
                    "relative_volume_10d_calc": 2.0,
                    "change|1W": 12.0,
                    "SMA20": 97.0,
                    "SMA50": 92.0,
                    "dollar_volume": 250_000_000.0,
                    "extension_pct": 3.09,
                    "trend_gap_pct": 5.43,
                },
                {
                    "ticker": "NASDAQ:BBB",
                    "symbol": "BBB",
                    "name": "BBB Corp",
                    "close": 55.0,
                    "volume": 1_500_000,
                    "market_cap_basic": 2_000_000_000,
                    "change": 4.5,
                    "RSI": 78.0,
                    "relative_volume_10d_calc": 1.6,
                    "change|1W": 8.2,
                    "SMA20": 50.0,
                    "SMA50": 48.0,
                    "dollar_volume": 82_500_000.0,
                    "extension_pct": 10.0,
                    "trend_gap_pct": 4.17,
                },
            ]
        )
        price_features = pd.DataFrame(
            [
                {
                    "symbol": "AAA",
                    "return_5d": 6.0,
                    "return_20d": 14.0,
                    "return_63d": 24.0,
                    "return_126d": 36.0,
                    "return_252d": 42.0,
                    "vol_20d": 2.0,
                    "vol_63d": 3.2,
                    "drawdown_63d": -9.0,
                    "distance_to_52w_high": -4.0,
                },
                {
                    "symbol": "BBB",
                    "return_5d": 2.0,
                    "return_20d": 7.0,
                    "return_63d": 11.0,
                    "return_126d": 15.0,
                    "return_252d": 18.0,
                    "vol_20d": 4.0,
                    "vol_63d": 6.5,
                    "drawdown_63d": -22.0,
                    "distance_to_52w_high": -18.0,
                },
            ]
        )
        fundamental_features = pd.DataFrame(
            [
                {
                    "symbol": "AAA",
                    "current_ratio": 2.1,
                    "quick_ratio": 1.8,
                    "revenue_growth": 0.25,
                    "gross_margins": 0.62,
                    "profit_margins": 0.12,
                    "cash_to_debt": 1.1,
                    "fcf_yield": 0.04,
                    "distress_score": 0,
                    "fundamental_veto": False,
                },
                {
                    "symbol": "BBB",
                    "current_ratio": 0.3,
                    "quick_ratio": 0.2,
                    "revenue_growth": None,
                    "gross_margins": 0.0,
                    "profit_margins": -0.8,
                    "cash_to_debt": 0.05,
                    "fcf_yield": -0.2,
                    "distress_score": 6,
                    "fundamental_veto": True,
                },
            ]
        )

        ranked = screener.rank_candidates(screened, price_features, fundamental_features)

        self.assertEqual(ranked.iloc[0]["symbol"], "AAA")
        self.assertIn("composite_score", ranked.columns)
        self.assertIn("entry_zone_low", ranked.columns)
        self.assertIn("profit_target", ranked.columns)
        self.assertLessEqual(ranked.iloc[0]["risk_pct"], 8.0)
        self.assertGreater(ranked.iloc[0]["reward_risk"], 1.0)
        self.assertTrue(ranked.iloc[1]["fundamental_veto"])

    def test_select_final_candidates_skips_vetoed_names(self):
        ranked = pd.DataFrame(
            [
                {
                    "symbol": "SAFE",
                    "core_score": 80.0,
                    "moonshot_score": 70.0,
                    "composite_score": 77.0,
                    "high_proximity_score": 0.8,
                    "liquidity_score": 0.9,
                    "size_score": 0.4,
                    "moonshot_eligible": True,
                    "fundamental_veto": False,
                },
                {
                    "symbol": "DISTRESS",
                    "core_score": 95.0,
                    "moonshot_score": 96.0,
                    "composite_score": 95.4,
                    "high_proximity_score": 1.0,
                    "liquidity_score": 0.8,
                    "size_score": 1.0,
                    "moonshot_eligible": True,
                    "fundamental_veto": True,
                },
                {
                    "symbol": "MOON",
                    "core_score": 72.0,
                    "moonshot_score": 88.0,
                    "composite_score": 76.8,
                    "high_proximity_score": 0.9,
                    "liquidity_score": 0.6,
                    "size_score": 0.9,
                    "moonshot_eligible": True,
                    "fundamental_veto": False,
                },
            ]
        )

        selected = screener.select_final_candidates(ranked, 2)

        self.assertEqual(set(selected["symbol"]), {"SAFE", "MOON"})
        self.assertNotIn("DISTRESS", set(selected["symbol"]))

    def test_select_final_candidates_respects_requested_count_and_global_order(self):
        ranked = pd.DataFrame(
            [
                {
                    "symbol": "CORE",
                    "core_score": 90.0,
                    "moonshot_score": 10.0,
                    "composite_score": 70.0,
                    "high_proximity_score": 0.5,
                    "liquidity_score": 0.7,
                    "size_score": 0.2,
                    "moonshot_eligible": False,
                    "fundamental_veto": False,
                },
                {
                    "symbol": "MOON",
                    "core_score": 20.0,
                    "moonshot_score": 95.0,
                    "composite_score": 80.0,
                    "high_proximity_score": 0.9,
                    "liquidity_score": 0.4,
                    "size_score": 0.9,
                    "moonshot_eligible": True,
                    "fundamental_veto": False,
                },
            ]
        )

        one_pick = screener.select_final_candidates(ranked, 1)
        two_picks = screener.select_final_candidates(ranked, 2)

        self.assertEqual(len(one_pick), 1)
        self.assertEqual(one_pick.iloc[0]["symbol"], "CORE")
        self.assertEqual(list(two_picks["symbol"]), ["MOON", "CORE"])

    def test_build_zapier_payloads_includes_signal_and_paper_trade_keys(self):
        ranked = pd.DataFrame(
            [
                {
                    "symbol": "NBIS",
                    "rank_position": 1,
                    "selection_bucket": "core",
                    "setup_type": "pullback_to_trend",
                    "close": 112.0,
                    "change": 16.14,
                    "change|1W": 25.37,
                    "return_63d": 11.63,
                    "return_126d": 17.0,
                    "distance_to_52w_high": -17.32,
                    "relative_volume_10d_calc": 3.22,
                    "composite_score": 61.19,
                    "core_score": 62.47,
                    "moonshot_score": 58.21,
                    "distress_score": 1,
                    "entry_zone_low": 107.52,
                    "entry_zone_high": 111.44,
                    "stop_loss": 100.72,
                    "profit_target": 126.99,
                    "risk_pct": 8.0,
                    "reward_risk": 2.0,
                    "position_size_pct": 1.0,
                    "fundamental_veto": False,
                }
            ]
        )

        payloads = screener.build_zapier_payloads(
            ranked=ranked,
            analysis_date="2026-03-11",
            run_dir=Path("reports/daily_screener/2026-03-11/20260312_010101"),
            market_regime={"label": "mixed", "spy_close": 676.33, "spy_50dma": 670.0, "spy_200dma": 657.81},
            skipped_analysis=True,
        )

        self.assertEqual(len(payloads), 1)
        payload = payloads[0]
        self.assertEqual(payload["signal_id"], "2026-03-11:NBIS")
        self.assertEqual(payload["signal_run_id"], "2026-03-11:20260312_010101:NBIS")
        self.assertEqual(payload["paper_trade_key"], "NBIS")
        self.assertEqual(payload["selection_bucket"], "core")
        self.assertTrue(payload["skipped_analysis"])

    def test_sanitize_zapier_payloads_converts_nan_to_none(self):
        payloads = [
            {
                "symbol": "NBIS",
                "distance_to_52w_high_pct": float("nan"),
                "return_126d_pct": pd.NA,
                "spy_close": 676.33,
            }
        ]

        sanitized = screener.sanitize_zapier_payloads(payloads)

        self.assertIsNone(sanitized[0]["distance_to_52w_high_pct"])
        self.assertIsNone(sanitized[0]["return_126d_pct"])
        json.dumps(sanitized[0], allow_nan=False)


if __name__ == "__main__":
    unittest.main()

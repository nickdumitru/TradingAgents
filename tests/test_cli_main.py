import tempfile
import unittest
from pathlib import Path

from cli.main import normalized_text, save_report_to_disk


class CliMainTests(unittest.TestCase):
    def test_normalized_text_flattens_content_blocks(self):
        content = [
            {"type": "text", "text": "Alpha"},
            {"type": "thinking", "thinking": "ignored"},
            {"type": "text", "text": "Beta"},
        ]

        self.assertEqual(normalized_text(content), "Alpha Beta")

    def test_save_report_to_disk_handles_structured_debate_content(self):
        final_state = {
            "market_report": [{"type": "text", "text": "Market report"}],
            "investment_debate_state": {
                "bull_history": [{"type": "text", "text": "Bull case"}],
                "bear_history": [{"type": "text", "text": "Bear case"}],
                "judge_decision": [{"type": "text", "text": "Manager decision"}],
            },
            "trader_investment_plan": [{"type": "text", "text": "Trader plan"}],
            "risk_debate_state": {
                "aggressive_history": [{"type": "text", "text": "Aggressive"}],
                "conservative_history": [{"type": "text", "text": "Conservative"}],
                "neutral_history": [{"type": "text", "text": "Neutral"}],
                "judge_decision": [{"type": "text", "text": "Final decision"}],
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            report_path = save_report_to_disk(final_state, "NVDA", Path(tmpdir))

            self.assertTrue(report_path.exists())
            self.assertIn("Manager decision", report_path.read_text())
            self.assertEqual((Path(tmpdir) / "2_research" / "manager.md").read_text(), "Manager decision")
            self.assertEqual((Path(tmpdir) / "5_portfolio" / "decision.md").read_text(), "Final decision")


if __name__ == "__main__":
    unittest.main()

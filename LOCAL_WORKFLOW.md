# Local Workflow

This repo is upstream `TradingAgents` plus a local screener/paper-trading layer.

## Daily Use

Generate ranked signals without LLM cost:

```bash
cd /Users/nick/repos/trading/TradingAgents
conda activate tradingagents
python daily_screener_and_trade.py --skip-analysis --top-candidates 8
```

Export the same signals to Zapier:

```bash
python daily_screener_and_trade.py --skip-analysis --top-candidates 8 --export-zapier
```

Run the slow LLM analysis only on a shortlist when needed:

```bash
python daily_screener_and_trade.py --top-candidates 5 --analysis-limit 2
```

## Evaluation

Evaluate saved signals without TradingAgents:

```bash
python evaluate_daily_screener.py
```

This writes walk-forward return summaries and trade-plan summaries under:

- `reports/daily_screener_evaluation/`

## Git Safety

- Secrets stay in `.env` and are ignored by Git.
- Generated outputs are ignored by Git:
  - `.firecrawl/`
  - `eval_results/`
  - `reports/daily_screener/`
  - `reports/daily_screener_evaluation/`
  - `results/`
- Track only the code, tests, and docs.

## Zapier / Sheets Contract

The screener exports one payload per selected ticker with:

- `signal_id = {analysis_date}:{symbol}`
- `signal_run_id = {analysis_date}:{run_timestamp}:{symbol}`
- `paper_trade_key = {symbol}`

Recommended duplicate policy:

- `Signals` sheet: append every payload row
- `Paper Trades` sheet: allow at most one `OPEN` trade per `paper_trade_key`

That means the same symbol can appear many times in signal history, but you do not accidentally create duplicate open paper trades for it each day.

Google Sheets setup and Apps Script live in:

- `google_sheets/README.md`
- `google_sheets/Code.gs`

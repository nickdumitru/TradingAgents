# Google Sheets Setup

This workflow assumes:

- `daily_screener_and_trade.py --skip-analysis --export-zapier` sends one webhook per selected ticker
- Zapier appends those payloads into a `Signals` tab
- Google Apps Script moves selected signals into a `PaperTrades` tab without creating duplicate open trades

## Sheet Tabs

Create these tabs:

- `Signals`
- `PaperTrades`
- `Dashboard` (optional)

## Signals Headers

Create these columns in row 1 of `Signals`:

```text
signal_run_id
signal_id
analysis_date
run_timestamp
symbol
rank_position
selection_bucket
setup_type
close
change_pct
change_1w_pct
return_63d_pct
return_126d_pct
distance_to_52w_high_pct
relative_volume_10d
composite_score
core_score
moonshot_score
distress_score
entry_zone_low
entry_zone_high
stop_loss
profit_target
risk_pct
reward_risk
position_size_pct
market_regime
paper_trade_key
paper_trade_action
paper_trade_sync_status
paper_trade_sync_at
paper_trade_notes
```

Notes:

- Zapier should populate the payload columns.
- `paper_trade_action`, `paper_trade_sync_status`, `paper_trade_sync_at`, and `paper_trade_notes` are manual/script columns.
- Recommended `paper_trade_action` values:
  - `OPEN`
  - `IGNORE`
  - blank

## PaperTrades Headers

Create these columns in row 1 of `PaperTrades`:

```text
paper_trade_key
symbol
status
opened_from_signal_id
opened_from_signal_run_id
selection_bucket
setup_type
signal_date
entry_zone_low
entry_zone_high
stop_loss
profit_target
risk_pct
reward_risk
position_size_pct
entry_date
entry_price
exit_date
exit_price
pnl_pct
last_signal_date
last_signal_score
last_signal_run_id
notes
created_at
updated_at
```

Notes:

- `status` should typically be `OPEN` or `CLOSED`.
- There should be at most one `OPEN` trade per `paper_trade_key`.

## Zapier Setup

Use your existing Catch Hook as the trigger.

Add a single Google Sheets action:

- App: `Google Sheets`
- Action: `Create Spreadsheet Row`
- Spreadsheet: your trading sheet
- Worksheet: `Signals`

Map the incoming webhook fields to the matching `Signals` columns.

Recommended behavior:

- Append every signal row.
- Do not try to dedupe in Zapier.
- Do not auto-create paper trades in Zapier.

## Apps Script Workflow

Paste [`Code.gs`](./Code.gs) into the spreadsheet's Apps Script editor.

That script adds a custom menu:

- `Trading Workflow -> Sync OPEN Signals`

What it does:

- scans the `Signals` tab
- finds rows where `paper_trade_action = OPEN`
- creates a new `OPEN` trade in `PaperTrades` if no open trade exists for that symbol
- otherwise updates the existing open trade's `last_signal_date`, `last_signal_score`, and `last_signal_run_id`
- writes a sync result back to `Signals`

This gives you:

- full signal history in `Signals`
- one active paper trade per symbol in `PaperTrades`

## Recommended Daily Use

1. Run the screener with Zapier export.
2. Review the new rows in `Signals`.
3. Mark the names you want to paper trade with `paper_trade_action = OPEN`.
4. In the sheet, run `Trading Workflow -> Sync OPEN Signals`.
5. Manage entries/exits manually in `PaperTrades`.

## Duplicate Policy

- `Signals`: always append every webhook row
- `PaperTrades`: only one `OPEN` row per `paper_trade_key`

That means the same stock can appear on many days in `Signals`, but you will not accidentally open a new paper trade every day it reappears.

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yfinance as yf

DEFAULT_REPORTS_DIR = Path("reports/daily_screener")
DEFAULT_OUTPUT_DIR = Path("reports/daily_screener_evaluation")
DEFAULT_HORIZONS = (1, 5, 20, 60, 120)
BENCHMARK_SYMBOL = "SPY"


@dataclass(frozen=True)
class RunRef:
    analysis_date: str
    run_timestamp: str
    directory: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Walk-forward evaluator for saved daily screener runs."
    )
    parser.add_argument(
        "--reports-dir",
        default=str(DEFAULT_REPORTS_DIR),
        help=f"Base directory containing screener runs. Default: {DEFAULT_REPORTS_DIR}.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for evaluation outputs. Default: {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--horizons",
        default=",".join(str(value) for value in DEFAULT_HORIZONS),
        help="Comma-separated trading-day horizons. Default: 1,5,20,60,120.",
    )
    parser.add_argument(
        "--entry-basis",
        choices=("next_open", "next_close", "signal_close"),
        default="next_open",
        help="Assumed entry timing. Default: next_open.",
    )
    parser.add_argument(
        "--all-runs",
        action="store_true",
        help="Evaluate every saved run instead of only the latest run per analysis date.",
    )
    parser.add_argument(
        "--benchmark",
        default=BENCHMARK_SYMBOL,
        help=f"Benchmark symbol for relative returns. Default: {BENCHMARK_SYMBOL}.",
    )
    return parser.parse_args()


def parse_horizons(raw_horizons: str) -> list[int]:
    horizons = sorted({int(part.strip()) for part in raw_horizons.split(",") if part.strip()})
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("Horizon list must contain positive integers.")
    return horizons


def discover_run_refs(reports_dir: Path) -> list[RunRef]:
    run_refs: list[RunRef] = []
    if not reports_dir.exists():
        return run_refs

    for csv_path in sorted(reports_dir.glob("*/*/ranked_candidates.csv")):
        run_dir = csv_path.parent
        run_refs.append(
            RunRef(
                analysis_date=run_dir.parent.name,
                run_timestamp=run_dir.name,
                directory=run_dir,
            )
        )
    return run_refs


def select_latest_run_refs(run_refs: Iterable[RunRef]) -> list[RunRef]:
    latest: dict[str, RunRef] = {}
    for run_ref in run_refs:
        current = latest.get(run_ref.analysis_date)
        if current is None or run_ref.run_timestamp > current.run_timestamp:
            latest[run_ref.analysis_date] = run_ref
    return sorted(latest.values(), key=lambda ref: (ref.analysis_date, ref.run_timestamp))


def load_ranked_runs(run_refs: Iterable[RunRef]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for run_ref in run_refs:
        ranked_path = run_ref.directory / "ranked_candidates.csv"
        summary_path = run_ref.directory / "run_summary.json"
        ranked = pd.read_csv(ranked_path)
        summary = load_summary(summary_path)

        ranked["analysis_date"] = run_ref.analysis_date
        ranked["run_timestamp"] = run_ref.run_timestamp
        ranked["run_directory"] = str(run_ref.directory)
        ranked["market_regime"] = summary.get("market_regime", {}).get("label")
        ranked["screened_count"] = summary.get("screened_count")
        ranked["rank_position"] = range(1, len(ranked) + 1)
        frames.append(ranked)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_summary(summary_path: Path) -> dict[str, Any]:
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text(encoding="utf-8"))


def make_output_dir(base_dir: Path) -> Path:
    timestamp = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    output_dir = base_dir / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def normalize_symbol_history(frame: pd.DataFrame) -> pd.DataFrame:
    history = frame.copy()
    history.columns = [
        str(column).strip().lower().replace(" ", "_")
        for column in history.columns
    ]
    history.index = pd.to_datetime(history.index).tz_localize(None)
    return history.dropna(how="all")


def download_market_history(symbols: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
    unique_symbols = list(dict.fromkeys(symbols))
    if not unique_symbols:
        return {}

    raw = yf.download(
        unique_symbols,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    histories: dict[str, pd.DataFrame] = {}
    if len(unique_symbols) == 1:
        histories[unique_symbols[0]] = normalize_symbol_history(raw)
        return histories

    for symbol in unique_symbols:
        symbol_frame: pd.DataFrame | None = None
        if isinstance(raw.columns, pd.MultiIndex):
            level0 = raw.columns.get_level_values(0)
            level1 = raw.columns.get_level_values(1)
            if symbol in level0:
                symbol_frame = raw[symbol]
            elif symbol in level1:
                symbol_frame = raw.xs(symbol, axis=1, level=1)
        if symbol_frame is None:
            continue
        histories[symbol] = normalize_symbol_history(symbol_frame)

    return histories


def resolve_entry(frame: pd.DataFrame, signal_date: str, entry_basis: str) -> tuple[int, float] | tuple[None, None]:
    signal_ts = pd.Timestamp(signal_date)
    dates = frame.index

    if entry_basis == "signal_close":
        entry_idx = dates.searchsorted(signal_ts, side="right") - 1
        if entry_idx < 0 or dates[entry_idx].normalize() > signal_ts.normalize():
            return None, None
        return entry_idx, float(frame.iloc[entry_idx]["close"])

    entry_idx = dates.searchsorted(signal_ts, side="right")
    if entry_idx >= len(frame):
        return None, None

    price_field = "open" if entry_basis == "next_open" else "close"
    price_value = frame.iloc[entry_idx].get(price_field)
    if pd.isna(price_value):
        return None, None
    return entry_idx, float(price_value)


def evaluate_horizon(
    frame: pd.DataFrame,
    signal_date: str,
    horizon: int,
    entry_basis: str,
) -> dict[str, float | int | None]:
    entry_idx, entry_price = resolve_entry(frame, signal_date, entry_basis)
    if entry_idx is None or entry_price is None:
        return {"entry_price": None, "exit_price": None, "return_pct": None, "mfe_pct": None, "mae_pct": None}

    if entry_basis == "next_open":
        target_idx = entry_idx + horizon - 1
    else:
        target_idx = entry_idx + horizon

    if target_idx >= len(frame):
        return {"entry_price": entry_price, "exit_price": None, "return_pct": None, "mfe_pct": None, "mae_pct": None}

    window = frame.iloc[entry_idx : target_idx + 1]
    exit_price = float(frame.iloc[target_idx]["close"])
    return_pct = ((exit_price / entry_price) - 1) * 100
    mfe_pct = ((float(window["high"].max()) / entry_price) - 1) * 100
    mae_pct = ((float(window["low"].min()) / entry_price) - 1) * 100

    return {
        "entry_price": entry_price,
        "exit_price": exit_price,
        "return_pct": return_pct,
        "mfe_pct": mfe_pct,
        "mae_pct": mae_pct,
    }


def simulate_trade_plan(
    frame: pd.DataFrame,
    signal_date: str,
    horizon: int,
    entry_zone_low: float,
    entry_zone_high: float,
    stop_loss: float,
    profit_target: float,
    stop_first: bool = True,
) -> dict[str, Any]:
    signal_ts = pd.Timestamp(signal_date)
    start_idx = frame.index.searchsorted(signal_ts, side="right")
    if start_idx >= len(frame):
        return empty_trade_plan_result("no_data")

    horizon_end_idx = min(start_idx + horizon - 1, len(frame) - 1)
    entry_idx, entry_price, entry_mode = find_trade_entry(
        frame=frame,
        start_idx=start_idx,
        end_idx=horizon_end_idx,
        entry_zone_low=entry_zone_low,
        entry_zone_high=entry_zone_high,
    )
    if entry_idx is None or entry_price is None:
        return empty_trade_plan_result("not_triggered")

    if entry_price <= stop_loss:
        return empty_trade_plan_result("invalidated_before_entry")

    for idx in range(entry_idx, horizon_end_idx + 1):
        bar = frame.iloc[idx]
        high = float(bar["high"])
        low = float(bar["low"])
        hit_target = high >= profit_target
        hit_stop = low <= stop_loss

        if hit_target and hit_stop:
            exit_reason = "stop" if stop_first else "target"
            exit_price = stop_loss if stop_first else profit_target
        elif hit_stop:
            exit_reason = "stop"
            exit_price = stop_loss
        elif hit_target:
            exit_reason = "target"
            exit_price = profit_target
        else:
            continue

        return {
            "trade_status": "closed",
            "trade_triggered": True,
            "entry_fill_price": entry_price,
            "entry_fill_date": frame.index[entry_idx].date().isoformat(),
            "entry_mode": entry_mode,
            "exit_reason": exit_reason,
            "exit_price": exit_price,
            "exit_date": frame.index[idx].date().isoformat(),
            "realized_return_pct": ((exit_price / entry_price) - 1) * 100,
            "days_to_entry": int(entry_idx - start_idx + 1),
            "days_in_trade": int(idx - entry_idx + 1),
        }

    exit_bar = frame.iloc[horizon_end_idx]
    exit_price = float(exit_bar["close"])
    return {
        "trade_status": "open",
        "trade_triggered": True,
        "entry_fill_price": entry_price,
        "entry_fill_date": frame.index[entry_idx].date().isoformat(),
        "entry_mode": entry_mode,
        "exit_reason": "open_at_horizon",
        "exit_price": exit_price,
        "exit_date": frame.index[horizon_end_idx].date().isoformat(),
        "realized_return_pct": ((exit_price / entry_price) - 1) * 100,
        "days_to_entry": int(entry_idx - start_idx + 1),
        "days_in_trade": int(horizon_end_idx - entry_idx + 1),
    }


def empty_trade_plan_result(trade_status: str) -> dict[str, Any]:
    return {
        "trade_status": trade_status,
        "trade_triggered": False,
        "entry_fill_price": None,
        "entry_fill_date": None,
        "entry_mode": None,
        "exit_reason": None,
        "exit_price": None,
        "exit_date": None,
        "realized_return_pct": None,
        "days_to_entry": None,
        "days_in_trade": None,
    }


def find_trade_entry(
    frame: pd.DataFrame,
    start_idx: int,
    end_idx: int,
    entry_zone_low: float,
    entry_zone_high: float,
) -> tuple[int | None, float | None, str | None]:
    for idx in range(start_idx, end_idx + 1):
        bar = frame.iloc[idx]
        open_price = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])

        if open_price <= entry_zone_high:
            return idx, open_price, "open_fill"
        if low <= entry_zone_high and high >= entry_zone_low:
            return idx, max(float(entry_zone_high), open_price), "limit_fill"

    return None, None, None


def evaluate_ranked_candidates(
    ranked_runs: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    benchmark_symbol: str,
    horizons: list[int],
    entry_basis: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    benchmark_history = histories.get(benchmark_symbol)

    for candidate in ranked_runs.to_dict(orient="records"):
        symbol = candidate["symbol"]
        history = histories.get(symbol)
        if history is None or history.empty:
            continue

        for horizon in horizons:
            metrics = evaluate_horizon(history, candidate["analysis_date"], horizon, entry_basis)
            benchmark_metrics = (
                evaluate_horizon(benchmark_history, candidate["analysis_date"], horizon, entry_basis)
                if benchmark_history is not None and not benchmark_history.empty
                else {"return_pct": None}
            )

            rows.append(
                {
                    **candidate,
                    "horizon_days": horizon,
                    "entry_basis": entry_basis,
                    "entry_price": metrics["entry_price"],
                    "exit_price": metrics["exit_price"],
                    "return_pct": metrics["return_pct"],
                    "mfe_pct": metrics["mfe_pct"],
                    "mae_pct": metrics["mae_pct"],
                    "benchmark_symbol": benchmark_symbol,
                    "benchmark_return_pct": benchmark_metrics.get("return_pct"),
                    "alpha_pct": (
                        None
                        if metrics["return_pct"] is None or benchmark_metrics.get("return_pct") is None
                        else metrics["return_pct"] - benchmark_metrics["return_pct"]
                    ),
                }
            )

    return pd.DataFrame(rows)


def evaluate_trade_plans(
    ranked_runs: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    horizons: list[int],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for candidate in ranked_runs.to_dict(orient="records"):
        history = histories.get(candidate["symbol"])
        if history is None or history.empty:
            continue

        for horizon in horizons:
            plan_metrics = simulate_trade_plan(
                frame=history,
                signal_date=candidate["analysis_date"],
                horizon=horizon,
                entry_zone_low=float(candidate["entry_zone_low"]),
                entry_zone_high=float(candidate["entry_zone_high"]),
                stop_loss=float(candidate["stop_loss"]),
                profit_target=float(candidate["profit_target"]),
            )
            rows.append(
                {
                    **candidate,
                    "horizon_days": horizon,
                    **plan_metrics,
                }
            )

    return pd.DataFrame(rows)


def summarize_by_horizon(evaluations: pd.DataFrame) -> pd.DataFrame:
    return summarize_grouped(evaluations, ["horizon_days"])


def summarize_by_bucket(evaluations: pd.DataFrame) -> pd.DataFrame:
    return summarize_grouped(evaluations, ["horizon_days", "selection_bucket"])


def summarize_by_rank(evaluations: pd.DataFrame) -> pd.DataFrame:
    return summarize_grouped(evaluations, ["horizon_days", "rank_position"])


def summarize_trade_plans(trade_plans: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if trade_plans.empty:
        return pd.DataFrame(
            columns=[*group_cols, "count", "trigger_rate", "target_hit_rate", "stop_hit_rate"]
        )

    working = trade_plans.copy()
    working["trade_triggered"] = working["trade_status"].isin(["closed", "open"])
    working["target_hit"] = working["exit_reason"].eq("target")
    working["stop_hit"] = working["exit_reason"].eq("stop")

    grouped = working.groupby(group_cols, dropna=False)
    summary = grouped.agg(
        count=("symbol", "count"),
        trigger_rate=("trade_triggered", "mean"),
        target_hit_rate=("target_hit", "mean"),
        stop_hit_rate=("stop_hit", "mean"),
        mean_realized_return_pct=("realized_return_pct", "mean"),
        median_realized_return_pct=("realized_return_pct", safe_series_median),
        median_days_to_entry=("days_to_entry", safe_series_median),
        median_days_in_trade=("days_in_trade", safe_series_median),
    ).reset_index()
    return summary.sort_values(group_cols).reset_index(drop=True)


def safe_series_median(series: pd.Series) -> float | None:
    clean = series.dropna()
    if clean.empty:
        return None
    return float(clean.median())


def summarize_grouped(evaluations: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    valid = evaluations[evaluations["return_pct"].notna()].copy()
    if valid.empty:
        return pd.DataFrame(columns=[*group_cols, "count", "mean_return_pct", "median_return_pct"])

    grouped = valid.groupby(group_cols, dropna=False)
    summary = grouped.agg(
        count=("symbol", "count"),
        mean_return_pct=("return_pct", "mean"),
        median_return_pct=("return_pct", "median"),
        hit_rate=("return_pct", lambda series: (series > 0).mean()),
        mean_alpha_pct=("alpha_pct", "mean"),
        median_alpha_pct=("alpha_pct", "median"),
        mean_mfe_pct=("mfe_pct", "mean"),
        mean_mae_pct=("mae_pct", "mean"),
        win_20pct_rate=("return_pct", lambda series: (series >= 20).mean()),
        win_50pct_rate=("return_pct", lambda series: (series >= 50).mean()),
    ).reset_index()
    return summary.sort_values(group_cols).reset_index(drop=True)


def build_overview(
    run_refs: list[RunRef],
    ranked_runs: pd.DataFrame,
    evaluations: pd.DataFrame,
    horizons: list[int],
    entry_basis: str,
    benchmark: str,
) -> dict[str, Any]:
    available = evaluations[evaluations["return_pct"].notna()].copy()
    return {
        "evaluated_run_count": len(run_refs),
        "evaluated_pick_count": int(len(ranked_runs)),
        "available_forward_rows": int(len(available)),
        "horizons": horizons,
        "entry_basis": entry_basis,
        "benchmark": benchmark,
        "analysis_dates": sorted({ref.analysis_date for ref in run_refs}),
    }


def print_summary(summary: pd.DataFrame, title: str) -> None:
    print(title)
    if summary.empty:
        print("No completed forward-return windows yet.\n")
        return
    print(summary.round(2).to_string(index=False))
    print()


def main() -> int:
    args = parse_args()
    horizons = parse_horizons(args.horizons)
    reports_dir = Path(args.reports_dir)
    output_dir = make_output_dir(Path(args.output_dir))

    run_refs = discover_run_refs(reports_dir)
    if not args.all_runs:
        run_refs = select_latest_run_refs(run_refs)
    if not run_refs:
        raise SystemExit(f"No screener runs found under {reports_dir}")

    ranked_runs = load_ranked_runs(run_refs)
    if ranked_runs.empty:
        raise SystemExit("No ranked candidate data found in the selected runs.")

    min_analysis_date = pd.Timestamp(min(ranked_runs["analysis_date"])) - timedelta(days=10)
    max_end_date = pd.Timestamp.utcnow().normalize() + timedelta(days=1)
    symbols = sorted(set(ranked_runs["symbol"])) + [args.benchmark]
    histories = download_market_history(
        symbols=symbols,
        start_date=min_analysis_date.date().isoformat(),
        end_date=max_end_date.date().isoformat(),
    )

    evaluations = evaluate_ranked_candidates(
        ranked_runs=ranked_runs,
        histories=histories,
        benchmark_symbol=args.benchmark,
        horizons=horizons,
        entry_basis=args.entry_basis,
    )
    trade_plans = evaluate_trade_plans(
        ranked_runs=ranked_runs,
        histories=histories,
        horizons=horizons,
    )

    overview = build_overview(
        run_refs=run_refs,
        ranked_runs=ranked_runs,
        evaluations=evaluations,
        horizons=horizons,
        entry_basis=args.entry_basis,
        benchmark=args.benchmark,
    )
    horizon_summary = summarize_by_horizon(evaluations)
    bucket_summary = summarize_by_bucket(evaluations)
    rank_summary = summarize_by_rank(evaluations)
    trade_plan_horizon_summary = summarize_trade_plans(trade_plans, ["horizon_days"])
    trade_plan_bucket_summary = summarize_trade_plans(trade_plans, ["horizon_days", "selection_bucket"])

    ranked_runs.to_csv(output_dir / "evaluated_run_manifest.csv", index=False)
    evaluations.to_csv(output_dir / "evaluated_picks.csv", index=False)
    trade_plans.to_csv(output_dir / "evaluated_trade_plans.csv", index=False)
    horizon_summary.to_csv(output_dir / "summary_by_horizon.csv", index=False)
    bucket_summary.to_csv(output_dir / "summary_by_bucket.csv", index=False)
    rank_summary.to_csv(output_dir / "summary_by_rank.csv", index=False)
    trade_plan_horizon_summary.to_csv(output_dir / "trade_plan_summary_by_horizon.csv", index=False)
    trade_plan_bucket_summary.to_csv(output_dir / "trade_plan_summary_by_bucket.csv", index=False)
    (output_dir / "overview.json").write_text(json.dumps(overview, indent=2), encoding="utf-8")

    print(f"Saved evaluation outputs to {output_dir}\n")
    print_summary(horizon_summary, "Summary By Horizon")
    print_summary(bucket_summary, "Summary By Horizon And Bucket")
    print_summary(trade_plan_horizon_summary, "Trade Plan Summary By Horizon")
    print_summary(trade_plan_bucket_summary, "Trade Plan Summary By Horizon And Bucket")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

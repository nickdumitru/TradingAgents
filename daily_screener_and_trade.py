"""
Daily Screener + TradingAgents Pipeline (Premium TradingView Edition - March 2026)
- Uses TradingView to screen liquid momentum names
- Enriches candidates with Yahoo Finance for a more stable ranking model
- Generates deterministic trade scaffolding before asking TradingAgents for analysis
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import requests
import yfinance as yf
from dotenv import load_dotenv
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.llm_clients.validators import validate_model
from tradingview_screener import Query, col

DEFAULT_SCREEN_LIMIT = 60
DEFAULT_ENRICHMENT_LIMIT = 40
DEFAULT_TOP_CANDIDATES = 12
DEFAULT_ANALYSIS_LIMIT = 8
DEFAULT_PRICE_PERIOD = "1y"
DEFAULT_OUTPUT_DIR = Path("reports/daily_screener")
DEFAULT_CORE_ALLOCATION = 0.67
DEFAULT_MOONSHOT_CAP = 10_000_000_000
DEFAULT_MIN_DOLLAR_VOLUME = 25_000_000
DEFAULT_ZAPIER_TIMEOUT_SECONDS = 15

SCREENER_COLUMNS = (
    "name",
    "close",
    "volume",
    "market_cap_basic",
    "change",
    "RSI",
    "relative_volume_10d_calc",
    "change|1W",
    "SMA20",
    "SMA50",
)

PROVIDER_ENV_VARS = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
    "xai": "XAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Screen momentum stocks and optionally run TradingAgents analysis."
    )
    parser.add_argument(
        "--analysis-date",
        help="Analysis date in YYYY-MM-DD format. Defaults to the most recent weekday.",
    )
    parser.add_argument(
        "--screen-limit",
        type=int,
        default=DEFAULT_SCREEN_LIMIT,
        help=f"Maximum number of TradingView matches to request. Default: {DEFAULT_SCREEN_LIMIT}.",
    )
    parser.add_argument(
        "--enrichment-limit",
        type=int,
        default=DEFAULT_ENRICHMENT_LIMIT,
        help=f"Maximum number of screened names to enrich with Yahoo Finance. Default: {DEFAULT_ENRICHMENT_LIMIT}.",
    )
    parser.add_argument(
        "--top-candidates",
        type=int,
        default=DEFAULT_TOP_CANDIDATES,
        help=f"Number of ranked candidates to keep. Default: {DEFAULT_TOP_CANDIDATES}.",
    )
    parser.add_argument(
        "--analysis-limit",
        type=int,
        default=DEFAULT_ANALYSIS_LIMIT,
        help=f"Number of ranked names to send to TradingAgents. Default: {DEFAULT_ANALYSIS_LIMIT}.",
    )
    parser.add_argument(
        "--price-period",
        default=DEFAULT_PRICE_PERIOD,
        help=f"Yahoo Finance lookback period. Default: {DEFAULT_PRICE_PERIOD}.",
    )
    parser.add_argument(
        "--skip-analysis",
        action="store_true",
        help="Stop after ranking and writing reports without calling TradingAgents.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory for CSV/JSON outputs. Default: {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--export-zapier",
        action="store_true",
        help="POST each selected signal to the Zapier webhook configured in ZAPIER_WEBHOOK_URL.",
    )
    parser.add_argument(
        "--zapier-webhook-url",
        help="Optional Zapier webhook URL override. Defaults to ZAPIER_WEBHOOK_URL from the environment.",
    )
    return parser.parse_args()


def build_default_config() -> dict[str, Any]:
    load_dotenv()

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["llm_provider"] = "anthropic"
    config["deep_think_llm"] = "claude-opus-4-6"
    config["quick_think_llm"] = "claude-sonnet-4-6"
    config["anthropic_max_tokens"] = 16000
    config["anthropic_thinking"] = {"type": "enabled", "budget_tokens": 10000}
    config["data_vendors"] = {
        "core_stock_apis": "alpha_vantage",
        "technical_indicators": "alpha_vantage",
        "fundamental_data": "alpha_vantage",
        "news_data": "alpha_vantage",
    }
    config["system_prompt_override"] = (
        "You are strictly long-only. Never suggest short positions, puts, "
        "inverse ETFs, or selling unless closing an existing long. "
        "Focus exclusively on medium-term swings (7-60 days). "
        "Always give: exact entry zone, hard stop-loss (max 7-8% risk), "
        "profit target, position size (1-2% of portfolio), and confidence score."
    )
    return config


def validate_runtime_config(config: dict[str, Any]) -> None:
    provider = config["llm_provider"].lower()
    required_env = PROVIDER_ENV_VARS.get(provider)

    if required_env and not os.getenv(required_env):
        raise EnvironmentError(f"Missing required environment variable: {required_env}")

    for model_key in ("deep_think_llm", "quick_think_llm"):
        model_name = config[model_key]
        if not validate_model(provider, model_name):
            raise ValueError(
                f"Model '{model_name}' is not valid for provider '{provider}'."
            )

    data_vendors = list(config.get("data_vendors", {}).values())
    tool_vendors = list(config.get("tool_vendors", {}).values())
    if "alpha_vantage" in data_vendors + tool_vendors and not os.getenv("ALPHA_VANTAGE_API_KEY"):
        raise EnvironmentError(
            "ALPHA_VANTAGE_API_KEY is required when any data vendor is set to alpha_vantage."
        )


def most_recent_trading_day(reference_date: date | None = None) -> date:
    current = reference_date or date.today()
    candidate = current - timedelta(days=1)
    while candidate.weekday() >= 5:
        candidate -= timedelta(days=1)
    return candidate


def resolve_analysis_date(explicit_date: str | None) -> str:
    if explicit_date:
        return explicit_date
    return most_recent_trading_day().isoformat()


def tv_symbol_to_yf(tv_ticker: str) -> str:
    """Convert TradingView ticker strings like NASDAQ:BRK.A to Yahoo Finance format."""
    symbol = tv_ticker.split(":", 1)[-1]
    return symbol.replace(".", "-")


def build_screen_query(limit: int) -> Query:
    return (
        Query()
        .select(*SCREENER_COLUMNS)
        .where(
            col("market_cap_basic") > 300_000_000,
            col("close") > 5,
            col("volume") > 500_000,
            col("change") > 2.5,
            col("RSI") > 50,
            col("relative_volume_10d_calc") > 1.2,
            col("change|1W") > 5,
            col("close") > col("SMA20"),
            col("close") > col("SMA50"),
        )
        .order_by("change", ascending=False)
        .limit(limit)
    )


def run_tradingview_screen(limit: int) -> tuple[int, pd.DataFrame]:
    print("🔍 Scanning with TradingView momentum filters...")
    row_count, df = build_screen_query(limit).get_scanner_data()

    if row_count == 0 or df.empty:
        raise RuntimeError("TradingView screener returned no candidates for the current filters.")

    screened = df.copy()
    screened["symbol"] = screened["ticker"].map(tv_symbol_to_yf)
    screened["dollar_volume"] = screened["close"] * screened["volume"]
    base_sma20 = screened["SMA20"].replace({0: pd.NA})
    base_sma50 = screened["SMA50"].replace({0: pd.NA})
    screened["extension_pct"] = ((screened["close"] - base_sma20) / base_sma20) * 100
    screened["trend_gap_pct"] = ((screened["SMA20"] - base_sma50) / base_sma50) * 100
    screened = screened[screened["dollar_volume"] >= DEFAULT_MIN_DOLLAR_VOLUME].copy()
    if screened.empty:
        raise RuntimeError("All screened names failed the minimum dollar-volume filter.")
    return row_count, screened


def normalize_close_history(raw_close_data: pd.DataFrame | pd.Series, symbols: Sequence[str]) -> pd.DataFrame:
    if isinstance(raw_close_data, pd.Series):
        return raw_close_data.to_frame(name=symbols[0]).dropna(how="all")

    close_frame = raw_close_data.copy()
    if isinstance(close_frame.columns, pd.MultiIndex):
        close_frame.columns = close_frame.columns.get_level_values(-1)
    return close_frame.dropna(how="all")


def compute_price_features(symbols: Sequence[str], period: str) -> pd.DataFrame:
    unique_symbols = list(dict.fromkeys(symbols))
    if not unique_symbols:
        return pd.DataFrame(columns=["symbol", "return_5d", "return_20d", "vol_20d"])

    raw_close_data = yf.download(
        unique_symbols,
        period=period,
        progress=False,
        threads=True,
        auto_adjust=False,
    )["Close"]

    close_history = normalize_close_history(raw_close_data, unique_symbols)
    if close_history.empty:
        raise RuntimeError("Yahoo Finance returned no price history for the screened candidates.")

    feature_rows: list[dict[str, float | str | None]] = []
    for symbol in unique_symbols:
        if symbol not in close_history.columns:
            continue

        series = close_history[symbol].dropna()
        if series.empty:
            continue

        feature_rows.append(
            {
                "symbol": symbol,
                "return_5d": safe_return(series, 5),
                "return_20d": safe_return(series, 20),
                "return_63d": safe_return(series, 63),
                "return_126d": safe_return(series, 126),
                "return_252d": safe_return(series, 252),
                "vol_20d": safe_volatility(series, 20),
                "vol_63d": safe_volatility(series, 63),
                "drawdown_63d": safe_drawdown(series, 63),
                "distance_to_52w_high": safe_distance_to_high(series, 252),
            }
        )

    return pd.DataFrame(feature_rows)


def get_info_float(info: dict[str, Any], key: str) -> float | None:
    value = info.get(key)
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def compute_fundamental_features(symbols: Sequence[str]) -> pd.DataFrame:
    rows: list[dict[str, float | str | bool | None]] = []

    for symbol in list(dict.fromkeys(symbols)):
        try:
            info = yf.Ticker(symbol).info
        except Exception:
            info = {}

        total_cash = get_info_float(info, "totalCash")
        total_debt = get_info_float(info, "totalDebt")
        market_cap = get_info_float(info, "marketCap")
        free_cashflow = get_info_float(info, "freeCashflow")
        current_ratio = get_info_float(info, "currentRatio")
        quick_ratio = get_info_float(info, "quickRatio")
        revenue_growth = get_info_float(info, "revenueGrowth")
        gross_margins = get_info_float(info, "grossMargins")
        profit_margins = get_info_float(info, "profitMargins")
        debt_to_equity = get_info_float(info, "debtToEquity")
        return_on_assets = get_info_float(info, "returnOnAssets")
        total_revenue = get_info_float(info, "totalRevenue")

        cash_to_debt = None
        if total_debt and total_debt > 0 and total_cash is not None:
            cash_to_debt = total_cash / total_debt

        fcf_yield = None
        if market_cap and market_cap > 0 and free_cashflow is not None:
            fcf_yield = free_cashflow / market_cap

        distress_score = calculate_distress_score(
            current_ratio=current_ratio,
            quick_ratio=quick_ratio,
            free_cashflow=free_cashflow,
            total_cash=total_cash,
            total_debt=total_debt,
            total_revenue=total_revenue,
            gross_margins=gross_margins,
            profit_margins=profit_margins,
            debt_to_equity=debt_to_equity,
            return_on_assets=return_on_assets,
        )

        rows.append(
            {
                "symbol": symbol,
                "current_ratio": current_ratio,
                "quick_ratio": quick_ratio,
                "revenue_growth": revenue_growth,
                "gross_margins": gross_margins,
                "profit_margins": profit_margins,
                "cash_to_debt": cash_to_debt,
                "fcf_yield": fcf_yield,
                "distress_score": distress_score,
                "fundamental_veto": distress_score >= 5,
            }
        )

    return pd.DataFrame(rows)


def calculate_distress_score(
    *,
    current_ratio: float | None,
    quick_ratio: float | None,
    free_cashflow: float | None,
    total_cash: float | None,
    total_debt: float | None,
    total_revenue: float | None,
    gross_margins: float | None,
    profit_margins: float | None,
    debt_to_equity: float | None,
    return_on_assets: float | None,
) -> int:
    score = 0

    if current_ratio is not None and current_ratio < 0.8:
        score += 1
    if quick_ratio is not None and quick_ratio < 0.8:
        score += 1
    if free_cashflow is not None and free_cashflow < 0:
        score += 1
    if total_cash is not None and total_debt is not None and total_cash * 2 < total_debt:
        score += 1
    if total_revenue in (None, 0.0) and (gross_margins in (None, 0.0)):
        score += 1
    if profit_margins is not None and profit_margins < -0.2:
        score += 1
    if debt_to_equity is not None and debt_to_equity > 150:
        score += 1
    if return_on_assets is not None and return_on_assets < -0.05:
        score += 1

    return score


def assess_market_regime(period: str = "1y") -> dict[str, float | str]:
    history = yf.download("SPY", period=period, progress=False, auto_adjust=False)["Close"].dropna()
    if isinstance(history, pd.DataFrame):
        history = history.squeeze(axis=1)
    if history.empty:
        return {"label": "unknown", "spy_close": float("nan"), "spy_50dma": float("nan"), "spy_200dma": float("nan")}

    spy_close = float(history.iloc[-1])
    spy_50dma = float(history.tail(50).mean())
    spy_200dma = float(history.tail(200).mean())

    if spy_close > spy_50dma > spy_200dma:
        label = "supportive"
    elif spy_close > spy_200dma:
        label = "mixed"
    else:
        label = "caution"

    return {
        "label": label,
        "spy_close": spy_close,
        "spy_50dma": spy_50dma,
        "spy_200dma": spy_200dma,
    }


def safe_return(series: pd.Series, periods: int) -> float | None:
    if len(series) <= periods:
        return None
    return float(series.pct_change(periods).iloc[-1] * 100)


def safe_volatility(series: pd.Series, periods: int) -> float | None:
    pct = series.pct_change().dropna()
    if len(pct) < periods:
        return None
    return float(pct.tail(periods).std() * 100)


def safe_drawdown(series: pd.Series, periods: int) -> float | None:
    if len(series) < periods:
        return None
    window = series.tail(periods)
    rolling_peak = window.cummax()
    drawdown = ((window / rolling_peak) - 1) * 100
    return float(drawdown.min())


def safe_distance_to_high(series: pd.Series, periods: int) -> float | None:
    if len(series) < 63:
        return None
    window = series.tail(min(periods, len(series)))
    high = window.max()
    if not high:
        return None
    return float(((window.iloc[-1] / high) - 1) * 100)


def percentile_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    score = series.rank(pct=True, method="average")
    if not higher_is_better:
        score = 1 - score
    return score.fillna(0.5)


def rank_candidates(
    screened: pd.DataFrame,
    price_features: pd.DataFrame,
    fundamental_features: pd.DataFrame,
) -> pd.DataFrame:
    ranked = screened.merge(price_features, on="symbol", how="left")
    ranked = ranked.merge(fundamental_features, on="symbol", how="left")
    ranked["rsi_balance"] = -(ranked["RSI"] - 68).abs()
    ranked["extension_balance"] = -ranked["extension_pct"].clip(lower=0)
    ranked["volatility_balance"] = -ranked["vol_20d"]
    ranked["swing_volatility_balance"] = -ranked["vol_63d"]
    ranked["drawdown_balance"] = ranked["drawdown_63d"]
    ranked["size_balance"] = -ranked["market_cap_basic"]

    ranked["weekly_momentum_score"] = percentile_score(ranked["change|1W"])
    ranked["monthly_momentum_score"] = percentile_score(ranked["return_20d"])
    ranked["quarterly_momentum_score"] = percentile_score(ranked["return_63d"])
    ranked["semiannual_momentum_score"] = percentile_score(ranked["return_126d"])
    ranked["yearly_momentum_score"] = percentile_score(ranked["return_252d"])
    ranked["liquidity_score"] = percentile_score(ranked["dollar_volume"])
    ranked["volume_confirmation_score"] = percentile_score(ranked["relative_volume_10d_calc"])
    ranked["rsi_score"] = percentile_score(ranked["rsi_balance"])
    ranked["extension_score"] = percentile_score(ranked["extension_balance"])
    ranked["volatility_score"] = percentile_score(ranked["volatility_balance"])
    ranked["swing_volatility_score"] = percentile_score(ranked["swing_volatility_balance"])
    ranked["drawdown_score"] = percentile_score(ranked["drawdown_balance"])
    ranked["high_proximity_score"] = percentile_score(ranked["distance_to_52w_high"])
    ranked["trend_gap_score"] = percentile_score(ranked["trend_gap_pct"])
    ranked["size_score"] = percentile_score(ranked["size_balance"])
    ranked["liquidity_health_score"] = percentile_score(ranked["current_ratio"])
    ranked["cash_buffer_score"] = percentile_score(ranked["cash_to_debt"])
    ranked["fcf_yield_score"] = percentile_score(ranked["fcf_yield"])
    ranked["profitability_health_score"] = percentile_score(ranked["profit_margins"])
    ranked["revenue_growth_score"] = percentile_score(ranked["revenue_growth"])
    ranked["fundamental_quality_score"] = (
        0.35 * ranked["liquidity_health_score"]
        + 0.25 * ranked["cash_buffer_score"]
        + 0.15 * ranked["fcf_yield_score"]
        + 0.15 * ranked["profitability_health_score"]
        + 0.10 * ranked["revenue_growth_score"]
    )
    ranked["distress_penalty"] = ranked["distress_score"].fillna(0) * 7

    ranked["core_score"] = 100 * (
        0.18 * ranked["semiannual_momentum_score"]
        + 0.16 * ranked["quarterly_momentum_score"]
        + 0.12 * ranked["high_proximity_score"]
        + 0.10 * ranked["weekly_momentum_score"]
        + 0.09 * ranked["liquidity_score"]
        + 0.09 * ranked["volume_confirmation_score"]
        + 0.06 * ranked["trend_gap_score"]
        + 0.04 * ranked["rsi_score"]
        + 0.02 * ranked["extension_score"]
        + 0.02 * ranked["volatility_score"]
        + 0.12 * ranked["fundamental_quality_score"]
    ) - ranked["distress_penalty"]
    ranked["moonshot_score"] = 100 * (
        0.23 * ranked["semiannual_momentum_score"]
        + 0.18 * ranked["quarterly_momentum_score"]
        + 0.14 * ranked["high_proximity_score"]
        + 0.10 * ranked["monthly_momentum_score"]
        + 0.10 * ranked["volume_confirmation_score"]
        + 0.08 * ranked["size_score"]
        + 0.05 * ranked["liquidity_score"]
        + 0.03 * ranked["trend_gap_score"]
        + 0.02 * ranked["extension_score"]
        + 0.02 * ranked["drawdown_score"]
        + 0.05 * ranked["fundamental_quality_score"]
    ) - (ranked["distress_penalty"] * 0.8)
    ranked["composite_score"] = 0.7 * ranked["core_score"] + 0.3 * ranked["moonshot_score"]
    ranked["moonshot_eligible"] = (
        (ranked["market_cap_basic"] <= DEFAULT_MOONSHOT_CAP)
        & (ranked["dollar_volume"] >= DEFAULT_MIN_DOLLAR_VOLUME)
        & (~ranked["fundamental_veto"].fillna(False))
    )

    trade_plans = pd.DataFrame(build_trade_plan(row) for _, row in ranked.iterrows())
    ranked = pd.concat([ranked.reset_index(drop=True), trade_plans], axis=1)
    return ranked.sort_values(
        ["composite_score", "semiannual_momentum_score", "high_proximity_score"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def select_final_candidates(ranked: pd.DataFrame, top_candidates: int) -> pd.DataFrame:
    if ranked.empty or top_candidates <= 0:
        return ranked.copy()

    eligible = ranked[~ranked["fundamental_veto"].fillna(False)].copy()
    if eligible.empty:
        eligible = ranked.copy()

    core_slots = min(top_candidates, max(1, round(top_candidates * DEFAULT_CORE_ALLOCATION)))
    moonshot_slots = max(0, top_candidates - core_slots)

    core = eligible.sort_values(
        ["core_score", "high_proximity_score", "liquidity_score"],
        ascending=[False, False, False],
    ).head(core_slots).copy()
    core["selection_bucket"] = "core"
    core["selected_score"] = core["core_score"]

    moonshot_pool = eligible[eligible["moonshot_eligible"]].copy()
    moonshots = moonshot_pool[~moonshot_pool["symbol"].isin(core["symbol"])].sort_values(
        ["moonshot_score", "high_proximity_score", "size_score"],
        ascending=[False, False, False],
    ).head(moonshot_slots).copy()
    moonshots["selection_bucket"] = "moonshot"
    moonshots["selected_score"] = moonshots["moonshot_score"]

    selected = pd.concat([core, moonshots], ignore_index=True)

    if len(selected) < top_candidates:
        filler = eligible[~eligible["symbol"].isin(selected["symbol"])].sort_values(
            ["composite_score", "core_score"],
            ascending=[False, False],
        ).head(top_candidates - len(selected)).copy()
        filler["selection_bucket"] = "blended"
        filler["selected_score"] = filler["composite_score"]
        selected = pd.concat([selected, filler], ignore_index=True)

    return (
        selected.sort_values(
            ["selected_score", "composite_score", "high_proximity_score"],
            ascending=[False, False, False],
        )
        .head(top_candidates)
        .reset_index(drop=True)
    )


def build_trade_plan(row: pd.Series) -> dict[str, float | str]:
    close = float(row["close"])
    sma20 = float(row["SMA20"])
    sma50 = float(row["SMA50"])
    extension_pct = float(row.get("extension_pct") or 0.0)

    if extension_pct <= 3:
        setup_type = "momentum_continuation"
        entry_low = close * 0.99
        entry_high = close * 1.01
    else:
        setup_type = "pullback_to_trend"
        entry_low = max(sma20, close * 0.96)
        entry_high = min(close * 0.995, close)
        if entry_high <= entry_low:
            entry_high = entry_low * 1.01

    entry_mid = (entry_low + entry_high) / 2
    base_stop = min(sma50 * 0.99, entry_low * 0.95)
    max_risk_stop = entry_mid * 0.92
    stop_loss = max(base_stop, max_risk_stop)
    stop_loss = min(stop_loss, entry_low * 0.995)

    risk_pct = ((entry_mid - stop_loss) / entry_mid) * 100
    if risk_pct < 4:
        stop_loss = entry_mid * 0.96
        risk_pct = ((entry_mid - stop_loss) / entry_mid) * 100

    profit_target = entry_mid + 2 * (entry_mid - stop_loss)
    reward_risk = (profit_target - entry_mid) / (entry_mid - stop_loss)
    position_size_pct = 2.0 if risk_pct <= 5 else 1.5 if risk_pct <= 6.5 else 1.0

    return {
        "setup_type": setup_type,
        "entry_zone_low": round(entry_low, 2),
        "entry_zone_high": round(entry_high, 2),
        "stop_loss": round(stop_loss, 2),
        "profit_target": round(profit_target, 2),
        "risk_pct": round(min(risk_pct, 8.0), 2),
        "reward_risk": round(reward_risk, 2),
        "position_size_pct": round(position_size_pct, 2),
    }


def make_run_directory(base_dir: str | Path, analysis_date: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(base_dir) / analysis_date / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def print_ranked_candidates(ranked: pd.DataFrame, top_n: int) -> None:
    display = ranked.head(top_n)[
        [
            "selection_bucket",
            "symbol",
            "close",
            "change",
            "change|1W",
            "return_63d",
            "return_126d",
            "distance_to_52w_high",
            "relative_volume_10d_calc",
            "extension_pct",
            "distress_score",
            "core_score",
            "moonshot_score",
            "composite_score",
            "setup_type",
        ]
    ].copy()
    print("✅ Top candidates after scoring:\n")
    print(display.round(2).to_string(index=False))
    print()


def save_rankings(run_dir: Path, ranked: pd.DataFrame) -> None:
    ranked.to_csv(run_dir / "ranked_candidates.csv", index=False)
    (run_dir / "ranked_candidates.json").write_text(
        ranked.to_json(orient="records", indent=2),
        encoding="utf-8",
    )


def initialize_trading_agents(config: dict[str, Any]):
    from tradingagents.graph.trading_graph import TradingAgentsGraph

    return TradingAgentsGraph(config=config)


def run_trading_agents_analysis(
    ta,
    ranked: pd.DataFrame,
    analysis_date: str,
    analysis_limit: int,
) -> list[dict[str, Any]]:
    analysis_results: list[dict[str, Any]] = []

    for _, row in ranked.head(analysis_limit).iterrows():
        ticker = row["symbol"]
        print("=" * 70)
        print(f"📊 ANALYZING {ticker}")
        print("=" * 70)
        print(
            f"Setup: {row['setup_type']} | entry {row['entry_zone_low']}-{row['entry_zone_high']} "
            f"| stop {row['stop_loss']} | target {row['profit_target']}\n"
        )

        try:
            _, decision = ta.propagate(ticker, analysis_date)
            print(decision)
            print()
            analysis_results.append(
                {
                    "ticker": ticker,
                    "status": "ok",
                    "decision": decision,
                    "setup_type": row["setup_type"],
                    "entry_zone_low": row["entry_zone_low"],
                    "entry_zone_high": row["entry_zone_high"],
                    "stop_loss": row["stop_loss"],
                    "profit_target": row["profit_target"],
                    "composite_score": row["composite_score"],
                }
            )
        except Exception as exc:
            error_message = str(exc)
            print(f"❌ Analysis failed for {ticker}: {error_message}\n")
            analysis_results.append(
                {
                    "ticker": ticker,
                    "status": "error",
                    "error": error_message,
                    "setup_type": row["setup_type"],
                    "entry_zone_low": row["entry_zone_low"],
                    "entry_zone_high": row["entry_zone_high"],
                    "stop_loss": row["stop_loss"],
                    "profit_target": row["profit_target"],
                    "composite_score": row["composite_score"],
                }
            )

    return analysis_results


def save_summary(
    run_dir: Path,
    config: dict[str, Any],
    analysis_date: str,
    screened_count: int,
    ranked: pd.DataFrame,
    analysis_results: list[dict[str, Any]],
    skipped_analysis: bool,
    market_regime: dict[str, float | str],
) -> None:
    summary = {
        "analysis_date": analysis_date,
        "screened_count": screened_count,
        "ranked_count": int(len(ranked)),
        "llm_provider": config["llm_provider"],
        "deep_think_llm": config["deep_think_llm"],
        "quick_think_llm": config["quick_think_llm"],
        "skipped_analysis": skipped_analysis,
        "market_regime": market_regime,
        "top_ranked_candidates": json.loads(ranked.head(10).to_json(orient="records")),
        "analysis_results": analysis_results,
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def resolve_zapier_webhook_url(explicit_url: str | None) -> str | None:
    return explicit_url or os.getenv("ZAPIER_WEBHOOK_URL")


def build_zapier_payloads(
    ranked: pd.DataFrame,
    analysis_date: str,
    run_dir: Path,
    market_regime: dict[str, float | str],
    skipped_analysis: bool,
) -> list[dict[str, Any]]:
    run_timestamp = run_dir.name
    run_id = f"{analysis_date}:{run_timestamp}"
    payloads: list[dict[str, Any]] = []

    for row in ranked.to_dict(orient="records"):
        symbol = row["symbol"]
        payloads.append(
            {
                "event_type": "daily_screener_signal",
                "analysis_date": analysis_date,
                "run_timestamp": run_timestamp,
                "run_id": run_id,
                "signal_id": f"{analysis_date}:{symbol}",
                "signal_run_id": f"{analysis_date}:{run_timestamp}:{symbol}",
                "paper_trade_key": symbol,
                "symbol": symbol,
                "rank_position": int(row.get("rank_position", 0) or 0),
                "selection_bucket": row.get("selection_bucket"),
                "setup_type": row.get("setup_type"),
                "close": row.get("close"),
                "change_pct": row.get("change"),
                "change_1w_pct": row.get("change|1W"),
                "return_63d_pct": row.get("return_63d"),
                "return_126d_pct": row.get("return_126d"),
                "distance_to_52w_high_pct": row.get("distance_to_52w_high"),
                "relative_volume_10d": row.get("relative_volume_10d_calc"),
                "composite_score": row.get("composite_score"),
                "core_score": row.get("core_score"),
                "moonshot_score": row.get("moonshot_score"),
                "distress_score": row.get("distress_score"),
                "entry_zone_low": row.get("entry_zone_low"),
                "entry_zone_high": row.get("entry_zone_high"),
                "stop_loss": row.get("stop_loss"),
                "profit_target": row.get("profit_target"),
                "risk_pct": row.get("risk_pct"),
                "reward_risk": row.get("reward_risk"),
                "position_size_pct": row.get("position_size_pct"),
                "market_regime": market_regime.get("label"),
                "spy_close": market_regime.get("spy_close"),
                "spy_50dma": market_regime.get("spy_50dma"),
                "spy_200dma": market_regime.get("spy_200dma"),
                "fundamental_veto": bool(row.get("fundamental_veto", False)),
                "skipped_analysis": skipped_analysis,
                "run_directory": str(run_dir),
                "duplicate_policy": (
                    "Append every signal row to the Signals sheet. "
                    "In Paper Trades, create at most one OPEN trade per paper_trade_key."
                ),
            }
        )

    return payloads


def sanitize_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if value is None:
        return None
    if hasattr(value, "item") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return sanitize_json_value(value.item())
        except Exception:
            pass
    if pd.isna(value):
        return None
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def sanitize_zapier_payloads(payloads: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [sanitize_json_value(payload) for payload in payloads]


def export_signals_to_zapier(webhook_url: str, payloads: Sequence[dict[str, Any]]) -> None:
    exported = 0

    for payload in sanitize_zapier_payloads(payloads):
        response = requests.post(
            webhook_url,
            json=payload,
            timeout=DEFAULT_ZAPIER_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        exported += 1

    print(f"📤 Exported {exported} signals to Zapier.\n")


def main() -> int:
    args = parse_args()
    config = build_default_config()
    validate_runtime_config(config)

    analysis_date = resolve_analysis_date(args.analysis_date)
    run_dir = make_run_directory(args.output_dir, analysis_date)
    market_regime = assess_market_regime()

    screened_count, screened = run_tradingview_screen(args.screen_limit)
    print(f"✅ Found {screened_count} screened candidates — enriching with Yahoo Finance...")
    print(
        f"📈 Market regime: {market_regime['label']} "
        f"(SPY close {market_regime['spy_close']:.2f} vs 200DMA {market_regime['spy_200dma']:.2f})\n"
    )

    symbols = screened["symbol"].tolist()[: args.enrichment_limit]
    price_features = compute_price_features(symbols, args.price_period)
    fundamental_features = compute_fundamental_features(symbols)
    ranked = rank_candidates(
        screened[screened["symbol"].isin(symbols)].copy(),
        price_features,
        fundamental_features,
    )
    ranked = select_final_candidates(ranked, args.top_candidates)
    ranked["rank_position"] = range(1, len(ranked) + 1)

    print_ranked_candidates(ranked, min(args.top_candidates, len(ranked)))
    save_rankings(run_dir, ranked)

    analysis_results: list[dict[str, Any]] = []
    if args.skip_analysis:
        print("⏭️  Skipping TradingAgents analysis. Ranked candidates have been saved.\n")
    else:
        print(
            f"🚀 Running multi-agent analysis for {analysis_date} "
            f"({config['deep_think_llm']} + {config['quick_think_llm']})\n"
        )
        ta = initialize_trading_agents(config)
        analysis_results = run_trading_agents_analysis(
            ta=ta,
            ranked=ranked,
            analysis_date=analysis_date,
            analysis_limit=args.analysis_limit,
        )

    save_summary(
        run_dir=run_dir,
        config=config,
        analysis_date=analysis_date,
        screened_count=screened_count,
        ranked=ranked,
        analysis_results=analysis_results,
        skipped_analysis=args.skip_analysis,
        market_regime=market_regime,
    )

    if args.export_zapier:
        webhook_url = resolve_zapier_webhook_url(args.zapier_webhook_url)
        if not webhook_url:
            raise EnvironmentError(
                "Zapier export requested but no webhook URL was provided. "
                "Set ZAPIER_WEBHOOK_URL or pass --zapier-webhook-url."
            )
        payloads = build_zapier_payloads(
            ranked=ranked,
            analysis_date=analysis_date,
            run_dir=run_dir,
            market_regime=market_regime,
            skipped_analysis=args.skip_analysis,
        )
        export_signals_to_zapier(webhook_url, payloads)

    print(f"✅ Pipeline complete. Reports saved to {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Project 1 — Bull vs Bear AI debate.

Two rule-based 'agents' argue from REAL computed metrics (momentum,
valuation proxy, volatility, revenue growth from EDGAR). A third function
judges on points. If ANTHROPIC_API_KEY is set, `claude_polish()` can rewrite
the debate with Claude — strictly optional; the core needs no key and
never invents numbers: every claim traces to `compute_metrics()`.
"""
from __future__ import annotations

import json
import os
import urllib.request

import pandas as pd

from .live_data import get_price_history, get_revenue_growth


def compute_metrics(df: pd.DataFrame, revenue_growth_pct: float | None = None) -> dict:
    close = df["close"].astype(float)
    last = float(close.iloc[-1])
    def ret(n):
        return float(last / close.iloc[-n - 1] - 1) * 100 if len(close) > n else 0.0
    daily = close.pct_change().dropna()
    high52 = float(close.max())
    return {
        "last_close": round(last, 2),
        "return_1m_pct": round(ret(21), 2),
        "return_3m_pct": round(ret(63), 2),
        "return_6m_pct": round(ret(126), 2),
        "volatility_30d_ann_pct": round(float(daily.tail(30).std()) * (252 ** 0.5) * 100, 2),
        "pct_below_52w_high": round(float(last / high52 - 1) * 100, 2),
        "sma50_above_sma200": bool(close.tail(50).mean() > close.tail(200).mean()) if len(close) >= 200 else None,
        "max_drawdown_pct": round(float((close / close.cummax() - 1).min()) * 100, 2),
        "revenue_growth_yoy_pct": (round(revenue_growth_pct, 2) if revenue_growth_pct is not None else None),
    }


def bull_case(m: dict) -> list[str]:
    pts = []
    if m["return_3m_pct"] > 0:
        pts.append(f"Momentum is positive: +{m['return_3m_pct']}% over the last 3 months.")
    if m["sma50_above_sma200"]:
        pts.append("Trend structure is healthy: 50-day average sits above the 200-day average.")
    if m["pct_below_52w_high"] > -10:
        pts.append(f"Price is only {abs(m['pct_below_52w_high'])}% below its 52-week high — buyers are in control.")
    if m.get("revenue_growth_yoy_pct") is not None and m["revenue_growth_yoy_pct"] > 0:
        pts.append(f"Fundamentals confirm: revenue grew {m['revenue_growth_yoy_pct']}% YoY in the latest 10-K (EDGAR XBRL).")
    if m["volatility_30d_ann_pct"] < 25:
        pts.append(f"Volatility is contained at {m['volatility_30d_ann_pct']}% annualised — not a distressed tape.")
    return pts or ["No strong bullish evidence in the computed metrics."]


def bear_case(m: dict) -> list[str]:
    pts = []
    if m["return_3m_pct"] < 0:
        pts.append(f"Momentum is negative: {m['return_3m_pct']}% over the last 3 months.")
    if m["sma50_above_sma200"] is False:
        pts.append("Trend structure is broken: 50-day average is below the 200-day average.")
    if m["pct_below_52w_high"] <= -10:
        pts.append(f"Price is {abs(m['pct_below_52w_high'])}% below its 52-week high — sustained selling pressure.")
    if m.get("revenue_growth_yoy_pct") is not None and m["revenue_growth_yoy_pct"] < 0:
        pts.append(f"Revenue shrank {abs(m['revenue_growth_yoy_pct'])}% YoY in the latest 10-K (EDGAR XBRL).")
    if m["volatility_30d_ann_pct"] >= 25:
        pts.append(f"Volatility is elevated at {m['volatility_30d_ann_pct']}% annualised — risk is being repriced.")
    if m["max_drawdown_pct"] <= -20:
        pts.append(f"The past year contains a {abs(m['max_drawdown_pct'])}% peak-to-trough drawdown.")
    return pts or ["No strong bearish evidence in the computed metrics."]


def judge(m: dict) -> dict:
    score = 0.0
    score += max(-2.0, min(2.0, m["return_3m_pct"] / 10.0))
    score += 1.0 if m["sma50_above_sma200"] else (-1.0 if m["sma50_above_sma200"] is False else 0.0)
    score += 0.5 if m["pct_below_52w_high"] > -10 else -0.5
    if m.get("revenue_growth_yoy_pct") is not None:
        score += max(-1.5, min(1.5, m["revenue_growth_yoy_pct"] / 10.0))
    score -= 0.5 if m["volatility_30d_ann_pct"] >= 35 else 0.0
    verdict = "BULL wins" if score > 0.5 else ("BEAR wins" if score < -0.5 else "DRAW — no clear edge")
    return {"score": round(score, 2), "verdict": verdict}


def run_debate(symbol: str, df: pd.DataFrame | None = None) -> dict:
    source = "supplied data"
    if df is None:
        df, source = get_price_history(symbol)
    rev, rev_source = get_revenue_growth(symbol)
    m = compute_metrics(df, rev)
    return {
        "symbol": symbol.upper(), "price_source": source, "revenue_source": rev_source,
        "metrics": m, "bull": bull_case(m), "bear": bear_case(m), "judge": judge(m),
    }


def claude_polish(debate: dict) -> str | None:
    """OPTIONAL: rewrite with Claude if ANTHROPIC_API_KEY is set. Else None."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    body = json.dumps({
        "model": "claude-sonnet-4-5", "max_tokens": 600,
        "messages": [{"role": "user", "content":
                      "Rewrite this data-grounded bull/bear debate as a short, lively "
                      "exchange. Do not add any numbers not present here:\n"
                      + json.dumps(debate, indent=2)}],
    }).encode()
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=body,
                                 headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                          "content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read())["content"][0]["text"]
    except Exception:
        return None

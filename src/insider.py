"""Project 3 — Insider cluster-buy radar.

One insider buying is noise. Three or more insiders buying open-market
stock inside a short window is one of the best-documented signals in the
academic literature. This module:

  * LIVE: lists recent Form 4 filings for a ticker from SEC EDGAR
    (key-free submissions API).
  * CORE: `detect_clusters()` runs on any transaction table with columns
    insider, date, transaction_code ('P' = open-market purchase,
    'S' = sale), shares, price — e.g. parsed from Form 4 XML or the
    labelled SAMPLE table in `sample_transactions()`.

PostgreSQL (in the reel's stack) is optional storage; pandas is the core.
"""
from __future__ import annotations

import pandas as pd

from .live_data import get_recent_filings


def sample_transactions() -> pd.DataFrame:
    rows = [
        # A clear cluster: 3 insiders buying within 10 days
        ("CEO A. Rao", "2026-10-03", "P", 12000, 41.2),
        ("CFO M. Iyer", "2026-10-07", "P", 8000, 42.0),
        ("Director S. Khan", "2026-10-12", "P", 5000, 43.1),
        # Routine noise: a lone sale, an option exercise-style purchase
        ("VP J. Doe", "2026-09-01", "S", 2000, 39.0),
        ("Director L. Park", "2026-08-15", "P", 1500, 36.5),
        ("CFO M. Iyer", "2026-05-20", "S", 3000, 33.0),
    ]
    df = pd.DataFrame(rows, columns=["insider", "date", "transaction_code", "shares", "price"])
    df["date"] = pd.to_datetime(df["date"])
    df.attrs["label"] = "SAMPLE transactions (illustrative — live Form 4 list comes from EDGAR)"
    return df


def detect_clusters(df: pd.DataFrame, window_days: int = 14, min_insiders: int = 3,
                    min_total_value: float = 0.0) -> list[dict]:
    """Sliding-window cluster detection over open-market purchases."""
    buys = df[df["transaction_code"] == "P"].copy().sort_values("date")
    if buys.empty:
        return []
    buys["value"] = buys["shares"] * buys["price"]
    clusters, seen_starts = [], set()
    dates = buys["date"].tolist()
    for i, start in enumerate(dates):
        window = buys[(buys["date"] >= start) & (buys["date"] <= start + pd.Timedelta(days=window_days))]
        insiders = sorted(window["insider"].unique())
        total_value = float(window["value"].sum())
        if len(insiders) >= min_insiders and total_value >= min_total_value:
            key = (str(window["date"].min().date()), tuple(insiders))
            if key in seen_starts:
                continue
            seen_starts.add(key)
            clusters.append({
                "start": str(window["date"].min().date()),
                "end": str(window["date"].max().date()),
                "insiders": insiders,
                "n_insiders": len(insiders),
                "n_transactions": int(len(window)),
                "total_shares": int(window["shares"].sum()),
                "total_value": round(total_value, 2),
                "signal": "CLUSTER BUY" if len(insiders) >= min_insiders else "watch",
            })
    return clusters


def live_form4_filings(ticker: str) -> tuple[pd.DataFrame, str]:
    """Recent Form 4 filings for a ticker, LIVE from SEC EDGAR."""
    return get_recent_filings(ticker, forms=("4",), limit=20)

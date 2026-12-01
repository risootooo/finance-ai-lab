"""Shared live-data layer — FREE sources only, no API keys.

Sources (all verified as key-free public endpoints):
  * Prices  : Yahoo chart API (primary, via stdlib urllib) and Stooq CSV
              (secondary). Stooq sometimes bot-blocks datacenter IPs, so
              Yahoo is tried first in practice and Stooq is the fallback.
  * SEC     : EDGAR company_tickers.json + data.sec.gov submissions API.
              EDGAR asks for a descriptive User-Agent — no key.
  * CPI     : BLS Public Data API v2 without a registration key
              (20 queries/day unregistered, plenty for this app).

Every function returns ``(data, source_label)``. When the network is
unavailable the label says ``SAMPLE (offline fallback)`` and the data is a
deterministic, clearly-labelled sample — never presented as live.
"""
from __future__ import annotations

import io
import json
import math
import urllib.request
import urllib.error
from datetime import datetime, timezone

import pandas as pd

USER_AGENT = "finance-ai-lab/1.0 (Samrat Banerjee; research project)"
EDGAR_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}
_TIMEOUT = 15


def _get(url: str, headers: dict | None = None) -> bytes:
    req = urllib.request.Request(url, headers=headers or {"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:  # noqa: S310 (fixed hosts)
        return resp.read()


# ---------------------------------------------------------------- prices
def sample_price_history(symbol: str, days: int = 252) -> pd.DataFrame:
    """Deterministic SAMPLE price history (labelled, never 'live')."""
    import random

    rng = random.Random(abs(hash(symbol.upper())) % (2**31))
    price, rows = 100.0, []
    start = pd.Timestamp("2025-01-02")
    dates = pd.bdate_range(start, periods=days)
    for i, d in enumerate(dates):
        drift = 0.0004 + 0.0009 * math.sin(i / 23.0)
        price *= math.exp(drift + rng.gauss(0, 0.014))
        vol = int(1_000_000 * (1 + abs(rng.gauss(0, 0.4))))
        rows.append(
            {
                "date": d,
                "open": price * 0.998,
                "high": price * 1.008,
                "low": price * 0.992,
                "close": price,
                "volume": vol,
            }
        )
    return pd.DataFrame(rows)


def _from_yahoo(symbol: str, range_: str = "1y") -> pd.DataFrame:
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/"
        f"{urllib.parse.quote(symbol.upper())}?range={range_}&interval=1d"
    )
    raw = json.loads(_get(url, {"User-Agent": "Mozilla/5.0 finance-ai-lab"}))
    result = raw["chart"]["result"][0]
    ts = result["timestamp"]
    q = result["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(ts, unit="s", utc=True).tz_localize(None),
            "open": q["open"],
            "high": q["high"],
            "low": q["low"],
            "close": q["close"],
            "volume": q["volume"],
        }
    ).dropna(subset=["close"])
    return df.reset_index(drop=True)


def _from_stooq(symbol: str) -> pd.DataFrame:
    sym = symbol.lower()
    if not sym.endswith(".us"):
        sym += ".us"
    url = f"https://stooq.com/q/d/l/?s={sym}&i=d"
    text = _get(url).decode("utf-8", "replace")
    if "<html" in text.lower() or "Date" not in text:
        raise ValueError("Stooq did not return CSV (bot check or bad symbol)")
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"])
    return df.rename(columns={"close": "close"})[
        ["date", "open", "high", "low", "close", "volume"]
    ].dropna()


def get_price_history(symbol: str) -> tuple[pd.DataFrame, str]:
    """Daily OHLCV for ~1 year. Returns (df, source_label)."""
    for fn, label in ((_from_yahoo, "LIVE — Yahoo chart API"),
                      (_from_stooq, "LIVE — Stooq CSV")):
        try:
            df = fn(symbol)
            if len(df) >= 20:
                return df, label
        except Exception:
            continue
    return sample_price_history(symbol), "SAMPLE (offline fallback — not live data)"


def get_quote(symbol: str) -> tuple[dict, str]:
    df, label = get_price_history(symbol)
    last, prev = df.iloc[-1], df.iloc[-2]
    quote = {
        "symbol": symbol.upper(),
        "close": float(last["close"]),
        "change_pct": float(last["close"] / prev["close"] - 1) * 100,
        "date": str(pd.Timestamp(last["date"]).date()),
        "source": label,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    return quote, label


# ------------------------------------------------------------------ SEC
def ticker_to_cik(ticker: str) -> tuple[int | None, str]:
    try:
        raw = json.loads(_get("https://www.sec.gov/files/company_tickers.json", EDGAR_HEADERS))
        for row in raw.values():
            if row["ticker"].upper() == ticker.upper():
                return int(row["cik_str"]), row["title"]
    except Exception:
        pass
    # Small built-in map so the app still resolves majors offline.
    known = {"AAPL": (320193, "Apple Inc."), "MSFT": (789019, "MICROSOFT CORP"),
             "NVDA": (1045810, "NVIDIA CORP"), "AMZN": (1018724, "AMAZON COM INC"),
             "GOOGL": (1652044, "Alphabet Inc."), "META": (1326801, "Meta Platforms, Inc."),
             "TSLA": (1318605, "Tesla, Inc."), "JPM": (19617, "JPMORGAN CHASE & CO")}
    if ticker.upper() in known:
        cik, title = known[ticker.upper()]
        return cik, title + " (offline lookup)"
    return None, ""


def get_recent_filings(ticker: str, forms: tuple[str, ...] = ("10-K", "10-Q", "4", "8-K"),
                       limit: int = 20) -> tuple[pd.DataFrame, str]:
    cik, _title = ticker_to_cik(ticker)
    if cik is None:
        return pd.DataFrame(), "UNAVAILABLE — unknown ticker"
    try:
        url = f"https://data.sec.gov/submissions/CIK{cik:010d}.json"
        raw = json.loads(_get(url, EDGAR_HEADERS))
        recent = raw["filings"]["recent"]
        df = pd.DataFrame(
            {
                "form": recent["form"],
                "filing_date": recent["filingDate"],
                "accession": recent["accessionNumber"],
                "report_date": recent.get("reportDate", [""] * len(recent["form"])),
            }
        )
        df = df[df["form"].isin(forms)].head(limit).reset_index(drop=True)
        return df, "LIVE — SEC EDGAR submissions API"
    except Exception:
        return pd.DataFrame(), "UNAVAILABLE (offline) — EDGAR not reachable"


def get_revenue_growth(ticker: str) -> tuple[float | None, str]:
    """Latest YoY revenue growth from EDGAR companyconcept (free, no key)."""
    cik, _ = ticker_to_cik(ticker)
    if cik is None:
        return None, "UNAVAILABLE — unknown ticker"
    for tag in ("RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"):
        try:
            url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json"
            raw = json.loads(_get(url, EDGAR_HEADERS))
            units = raw["units"]["USD"]
            annual = [u for u in units if u.get("form") == "10-K" and u.get("fp") == "FY"]
            annual.sort(key=lambda u: u["end"])
            if len(annual) >= 2:
                prev, last = annual[-2]["val"], annual[-1]["val"]
                if prev:
                    return float(last / prev - 1) * 100, "LIVE — SEC EDGAR XBRL companyconcept"
        except Exception:
            continue
    return None, "UNAVAILABLE — no XBRL revenue series found"


# ------------------------------------------------------------------ BLS
# Food at home = CUSR0000SAF1, All items = CUSR0000SA0 (seasonally adj.)
CPI_SERIES = {"Food at home": "CUSR0000SAF1", "All items": "CUSR0000SA0",
              "Energy": "CUSR0000SAE", "Shelter": "CUSR0000SAH1"}

_SAMPLE_CPI = {  # labelled sample, roughly the shape of 2024-25 US CPI
    "Food at home": [("2025-01", 100.0), ("2025-07", 101.8), ("2026-01", 103.1)],
    "All items": [("2025-01", 100.0), ("2025-07", 101.4), ("2026-01", 102.6)],
    "Energy": [("2025-01", 100.0), ("2025-07", 99.2), ("2026-01", 101.0)],
    "Shelter": [("2025-01", 100.0), ("2025-07", 102.0), ("2026-01", 103.9)],
}


def get_cpi_yoy(series_name: str = "Food at home") -> tuple[float | None, str]:
    """Latest 12-month % change for a BLS CPI series (key-free API)."""
    series = CPI_SERIES.get(series_name, "CUSR0000SAF1")
    try:
        url = f"https://api.bls.gov/publicAPI/v2/timeseries/data/{series}"
        raw = json.loads(_get(url))
        data = [d for d in raw["Results"]["series"][0]["data"] if d["value"] not in ("-", "")]
        data.sort(key=lambda d: (int(d["year"]), int(d["period"][1:])))
        if len(data) >= 13:
            last, year_ago = float(data[-1]["value"]), float(data[-13]["value"])
            return float(last / year_ago - 1) * 100, "LIVE — BLS Public API v2 (no key)"
    except Exception:
        pass
    pts = _SAMPLE_CPI.get(series_name, _SAMPLE_CPI["Food at home"])
    return float(pts[-1][1] / pts[0][1] - 1) * 100, "SAMPLE (offline fallback — not live data)"

"""Offline-safe tests: sample/supplied data only, no network in tests."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from src import bull_bear, earnings_stress, inflation, insider, live_data, mule


def test_sample_prices_shape():
    df = live_data.sample_price_history("AAPL", days=60)
    assert len(df) == 60 and (df["close"] > 0).all()
    assert list(df.columns) == ["date", "open", "high", "low", "close", "volume"]


def test_bull_bear_metrics_and_judge():
    df = live_data.sample_price_history("TEST", days=252)
    m = bull_bear.compute_metrics(df, revenue_growth_pct=8.0)
    assert m["revenue_growth_yoy_pct"] == 8.0
    assert bull_bear.bull_case(m)  # non-empty
    assert bull_bear.bear_case(m)
    j = bull_bear.judge(m)
    assert j["verdict"] in ("BULL wins", "BEAR wins", "DRAW — no clear edge")


def test_bull_bear_uptrend_scores_bullish():
    dates = pd.bdate_range("2025-01-02", periods=252)
    df = pd.DataFrame({"date": dates, "open": 100.0, "high": 101.0, "low": 99.0,
                       "close": [100 * (1.0015 ** i) for i in range(252)],
                       "volume": 1_000_000})
    m = bull_bear.compute_metrics(df, revenue_growth_pct=12.0)
    assert m["return_3m_pct"] > 0
    assert bull_bear.judge(m)["verdict"] == "BULL wins"


def test_personal_inflation_weighted():
    df = inflation.sample_receipts()
    r = inflation.personal_inflation(df)
    assert 0 < r["personal_inflation_pct"] < 20
    assert r["fastest_riser"]["item"] == "Eggs x 30"
    assert r["monthly_extra_cost"] == pytest.approx(
        r["monthly_spend_total"] * r["personal_inflation_pct"] / 100, abs=0.5)


def test_receipts_from_prices():
    raw = pd.DataFrame([{"item": "Milk", "category": "Food at home", "qty": 10,
                         "price_then": 60.0, "price_now": 66.0}])
    out = inflation.receipts_from_prices(raw)
    assert out.iloc[0]["price_change_pct"] == pytest.approx(10.0)
    assert out.iloc[0]["monthly_spend"] == 600.0


def test_insider_cluster_detected():
    clusters = insider.detect_clusters(insider.sample_transactions(),
                                       window_days=14, min_insiders=3)
    assert len(clusters) == 1
    c = clusters[0]
    assert c["n_insiders"] == 3 and c["signal"] == "CLUSTER BUY"
    assert c["total_value"] > 1_000_000


def test_insider_no_cluster_when_quiet():
    df = insider.sample_transactions()
    df = df[df["insider"] == "VP J. Doe"]
    assert insider.detect_clusters(df) == []


def test_mule_flags_planted_rings():
    res = mule.analyse()
    assert res["dataset_label"].startswith("SYNTHETIC")
    ring_members = {n for ring in res["rings"] for n in ring}
    assert {"MULE-A", "MULE-B", "MULE-C", "MULE-D"} <= ring_members
    assert "MULE-A" in res["flagged_accounts"]


def test_mule_normal_users_not_flagged():
    scores = mule.mule_scores(mule.synthetic_transactions())
    normal = scores[scores["account"].str.startswith("USER-")]
    assert (normal["mule_score"] < 0.6).all()


def test_earnings_stress_runs():
    df = live_data.sample_price_history("TEST", days=252)
    dates = [str(df["date"].iloc[150].date())]
    out = earnings_stress.stress_around_dates(df, dates)
    assert len(out) == 1
    assert 0 <= out.iloc[0]["stress_score_0_100"] <= 100


def test_transcript_sentiment():
    s = earnings_stress.transcript_sentiment(
        "We missed guidance amid challenging headwinds and weak demand, a difficult downturn.")
    p = earnings_stress.transcript_sentiment("A strong record quarter, growth beat expectations.")
    assert s["stress_score_0_100"] > p["stress_score_0_100"]

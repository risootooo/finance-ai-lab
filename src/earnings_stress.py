"""Project 5 — Earnings call stress detector.

HONEST SCOPE: the reel's version analyses CEO *voice* (Whisper + librosa +
FinBERT). Voice analysis needs the actual call audio and heavy models, so
it is an OPTIONAL extra here (`transcript_sentiment()` scores text you
supply, lexicon-based, no models). The CORE is a market-based stress proxy
that runs on free live prices today:

  For each earnings date, measure the market's stress signature in the
  [-1, +5] trading-day window: absolute abnormal return, volume spike vs
  the prior 30 days, and realised-vol jump. Then check the follow-through:
  did the stock keep falling over the next 20 sessions? That is the testable
  version of the reel's claim — 'did stress predict the next move?'
"""
from __future__ import annotations

import pandas as pd

NEGATIVE_WORDS = {"miss", "missed", "decline", "declined", "weak", "weakness",
                  "headwind", "headwinds", "challenging", "uncertainty", "uncertain",
                  "pressure", "pressures", "difficult", "downturn", "loss", "risk"}
POSITIVE_WORDS = {"beat", "strong", "growth", "record", "confidence", "confident",
                  "momentum", "exceeded", "raised", "robust", "demand"}


def transcript_sentiment(text: str) -> dict:
    """OPTIONAL extra: lexicon sentiment for a transcript the user supplies.
    (FinBERT would replace this scoring if installed — same interface.)"""
    words = [w.strip(".,;:!?()\"'").lower() for w in text.split()]
    neg = sum(w in NEGATIVE_WORDS for w in words)
    pos = sum(w in POSITIVE_WORDS for w in words)
    total = max(neg + pos, 1)
    return {"negative_hits": neg, "positive_hits": pos,
            "stress_score_0_100": round(100 * neg / total, 1)}


def stress_around_dates(df: pd.DataFrame, earnings_dates: list) -> pd.DataFrame:
    """Market stress proxy around each earnings date."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df["ret"] = df["close"].pct_change()
    rows = []
    for raw in earnings_dates:
        d = pd.Timestamp(raw)
        idx = df.index[df["date"] <= d]
        if len(idx) < 35:
            continue
        i = int(idx[-1])
        window = df.iloc[i:i + 6]
        if len(window) < 3:
            continue
        base_vol = float(df["volume"].iloc[max(0, i - 30):i].mean()) or 1.0
        vol_spike = float(window["volume"].max() / base_vol)
        event_ret = float(window["close"].iloc[-1] / df["close"].iloc[i - 1] - 1) * 100 if i >= 1 else 0.0
        vol_jump = float(window["ret"].std() / (df["ret"].iloc[max(0, i - 30):i].std() or 1e-9))
        stress = min(100.0, abs(event_ret) * 6 + max(0.0, vol_spike - 1) * 18 + max(0.0, vol_jump - 1) * 12)
        follow = df.iloc[i + 5:i + 26]
        follow_ret = (float(follow["close"].iloc[-1] / window["close"].iloc[-1] - 1) * 100
                      if len(follow) >= 10 else None)
        rows.append({
            "earnings_date": str(d.date()),
            "event_return_pct": round(event_ret, 2),
            "volume_spike_x": round(vol_spike, 2),
            "volatility_jump_x": round(vol_jump, 2),
            "stress_score_0_100": round(stress, 1),
            "next_20d_return_pct": (round(follow_ret, 2) if follow_ret is not None else None),
            "stress_predicted_fall": (bool(stress >= 50 and follow_ret is not None and follow_ret < 0)
                                      if follow_ret is not None else None),
        })
    return pd.DataFrame(rows)


def quarterly_dates_hint(df: pd.DataFrame) -> list[str]:
    """Approximate quarterly spacing from the price history itself —
    a HINT only (real earnings dates should be supplied by the user)."""
    dates = pd.to_datetime(df["date"])
    if len(dates) < 200:
        return []
    picks = [dates.iloc[int(len(dates) * f)] for f in (0.2, 0.45, 0.7, 0.92)]
    return [str(p.date()) for p in picks]

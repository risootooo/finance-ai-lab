#!/usr/bin/env python3
"""Finance AI Lab — Streamlit app with all 5 projects in one place.

Run:  streamlit run app.py
No API keys needed. Optional: ANTHROPIC_API_KEY enables the Claude polish
of the bull/bear debate. Every panel shows its data source label.
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import streamlit as st

from src import bull_bear, earnings_stress, inflation, insider, live_data, mule

st.set_page_config(page_title="Finance AI Lab", layout="wide")
st.title("Finance AI Lab — 5 finance AI projects, live free data")
st.caption("Sources: Yahoo / Stooq prices, SEC EDGAR, BLS CPI — no keys. "
           "Sample/synthetic data is always labelled.")

project = st.sidebar.selectbox(
    "Project",
    ["1 · Bull vs Bear debate", "2 · Personal inflation", "3 · Insider cluster radar",
     "4 · Money mule detector", "5 · Earnings stress"],
)
symbol = st.sidebar.text_input("Ticker", "AAPL").upper()

if project.startswith("1"):
    debate = bull_bear.run_debate(symbol)
    st.subheader(f"Bull vs Bear — {symbol}")
    st.caption(f"Prices: {debate['price_source']} · Revenue: {debate['revenue_source']}")
    st.json(debate["metrics"])
    c1, c2 = st.columns(2)
    c1.markdown("**🐂 Bull**\n\n" + "\n".join(f"- {p}" for p in debate["bull"]))
    c2.markdown("**🐻 Bear**\n\n" + "\n".join(f"- {p}" for p in debate["bear"]))
    st.success(f"Judge: {debate['judge']['verdict']} (score {debate['judge']['score']})")
    polished = bull_bear.claude_polish(debate)
    if polished:
        st.markdown("**Claude polish (optional extra):**\n\n" + polished)
    df, _ = live_data.get_price_history(symbol)
    st.line_chart(df.set_index("date")["close"])

elif project.startswith("2"):
    st.subheader("Personal inflation tracker")
    df = st.data_editor(inflation.sample_receipts(), num_rows="dynamic")
    st.caption(df.attrs.get("label", "your basket"))
    result = inflation.compare_with_cpi(df)
    st.metric("Your inflation", f"{result['personal_inflation_pct']}%")
    st.metric("Official CPI YoY", f"{result['official_cpi_yoy_pct']}%", help=result["cpi_source"])
    st.metric("Gap (pts)", result["gap_pct_points"])
    st.json(result)

elif project.startswith("3"):
    st.subheader(f"Insider cluster-buy radar — {symbol}")
    form4, src = insider.live_form4_filings(symbol)
    st.caption(f"Form 4 filings: {src}")
    st.dataframe(form4)
    st.markdown("Cluster detection (SAMPLE transactions — replace with parsed Form 4 data):")
    st.json(insider.detect_clusters(insider.sample_transactions()))
    st.dataframe(insider.sample_transactions())

elif project.startswith("4"):
    st.subheader("Money mule ring detector")
    res = mule.analyse()
    st.caption(res["dataset_label"])
    st.write(f"Flagged accounts (score ≥ 0.6): {res['flagged_accounts']}")
    st.write(f"Rings (directed cycles): {res['rings']}")
    st.dataframe(res["scores"])

else:
    st.subheader(f"Earnings stress detector (market proxy) — {symbol}")
    df, src = live_data.get_price_history(symbol)
    st.caption(f"Prices: {src}")
    dates_text = st.text_area(
        "Earnings dates (YYYY-MM-DD, one per line). Defaults are quarterly hints only.",
        "\n".join(earnings_stress.quarterly_dates_hint(df)))
    dates = [d.strip() for d in dates_text.splitlines() if d.strip()]
    st.dataframe(earnings_stress.stress_around_dates(df, dates))
    transcript = st.text_area("Optional: paste an earnings-call transcript excerpt "
                              "for lexicon sentiment scoring")
    if transcript:
        st.json(earnings_stress.transcript_sentiment(transcript))

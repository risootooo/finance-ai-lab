#!/usr/bin/env python3
"""Zero-install live server: stdlib http.server + pandas only.

Serves the same core results as the Streamlit app as plain HTML, so the
project can run anywhere Python exists:

    python3 server.py            # http://localhost:8000/?symbol=AAPL
    PORT=9000 python3 server.py

Every panel labels its data source (LIVE vs SAMPLE) — nothing is faked.
"""
from __future__ import annotations

import html
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src import bull_bear, earnings_stress, inflation, insider, live_data, mule  # noqa: E402


def _table(df, limit=15):
    if df is None or len(df) == 0:
        return "<p><em>no rows</em></p>"
    return df.head(limit).to_html(index=False, escape=True)


def render(symbol: str) -> str:
    symbol = (symbol or "AAPL").upper()
    parts = [f"<h1>Finance AI Lab</h1><p>Symbol: <b>{html.escape(symbol)}</b> "
             f"(change with ?symbol=MSFT)</p>"]

    debate = bull_bear.run_debate(symbol)
    m = debate["metrics"]
    parts.append("<h2>1 · Bull vs Bear AI debate</h2>")
    parts.append(f"<p>Price source: {html.escape(debate['price_source'])} · "
                 f"Revenue source: {html.escape(debate['revenue_source'])}</p>")
    parts.append("<ul>" + "".join(f"<li>{html.escape(str(k))}: {html.escape(str(v))}</li>"
                                  for k, v in m.items()) + "</ul>")
    parts.append("<b>Bull:</b><ul>" + "".join(f"<li>{html.escape(p)}</li>" for p in debate["bull"]) + "</ul>")
    parts.append("<b>Bear:</b><ul>" + "".join(f"<li>{html.escape(p)}</li>" for p in debate["bear"]) + "</ul>")
    parts.append(f"<p><b>Judge:</b> {html.escape(debate['judge']['verdict'])} "
                 f"(score {debate['judge']['score']})</p>")

    cmp_ = inflation.compare_with_cpi(inflation.sample_receipts())
    parts.append("<h2>2 · Personal inflation tracker</h2>")
    parts.append(f"<p>SAMPLE basket. Personal inflation: <b>{cmp_['personal_inflation_pct']}%</b> · "
                 f"Official CPI YoY: {cmp_['official_cpi_yoy_pct']}% "
                 f"({html.escape(cmp_['cpi_source'])}) · Gap: {cmp_['gap_pct_points']} pts</p>")

    form4, fsrc = insider.live_form4_filings(symbol)
    clusters = insider.detect_clusters(insider.sample_transactions())
    parts.append("<h2>3 · Insider cluster-buy radar</h2>")
    parts.append(f"<p>Recent Form 4 filings ({html.escape(fsrc)}):</p>" + _table(form4, 10))
    parts.append(f"<p>Cluster detection on SAMPLE transactions: {html.escape(str(clusters))}</p>")

    mres = mule.analyse()
    parts.append("<h2>4 · Money mule ring detector</h2>")
    parts.append(f"<p>{html.escape(mres['dataset_label'])} · {mres['n_transactions']} transactions · "
                 f"Flagged: {html.escape(', '.join(mres['flagged_accounts']) or 'none')} · "
                 f"Rings: {html.escape(str(mres['rings']))}</p>")
    parts.append(_table(mres["scores"], 10))

    df, src = live_data.get_price_history(symbol)
    hint = earnings_stress.quarterly_dates_hint(df)
    stress = earnings_stress.stress_around_dates(df, hint)
    parts.append("<h2>5 · Earnings stress detector (market proxy)</h2>")
    parts.append(f"<p>Prices: {html.escape(src)}. Dates below are quarterly HINTS from the "
                 "price history, not confirmed earnings dates.</p>" + _table(stress))

    parts.append("<hr><p><small>Live sources: Yahoo chart API / Stooq CSV, SEC EDGAR, "
                 "BLS Public API — all free, no keys. Synthetic/sample data is always labelled.</small></p>")
    return "<!doctype html><html><head><meta charset='utf-8'><title>Finance AI Lab</title></head><body>" \
        + "\n".join(parts) + "</body></html>"


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        qs = parse_qs(urlparse(self.path).query)
        symbol = qs.get("symbol", ["AAPL"])[0]
        try:
            body = render(symbol).encode()
            self.send_response(200)
        except Exception as exc:  # surface, never fake
            body = f"<h1>Error</h1><pre>{html.escape(str(exc))}</pre>".encode()
            self.send_response(500)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):  # quiet
        pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"Finance AI Lab server on http://localhost:{port}/")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()

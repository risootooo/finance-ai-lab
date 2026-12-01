# Finance AI Lab

**Five finance AI projects from one Instagram reel (@darshcoded), rebuilt as
working software on live, free market data — no API keys required.**

> Source reel: https://www.instagram.com/reel/Df7jPVGPf8U/ · Full study
> notes for every project: [NOTES.md](NOTES.md)

| # | Project | What it does | Core in this repo |
|---|---|---|---|
| 1 | **Bull vs Bear AI debate** | Two agents argue for/against a stock from real filings & metrics; a judge scores it | Metric-grounded bull/bear arguments + transparent judge; Claude polish optional |
| 2 | **Personal inflation tracker** | Your basket's real inflation vs official CPI | Spend-weighted personal inflation vs live BLS CPI; OCR optional |
| 3 | **Insider cluster-buy radar** | Alerts when ≥3 insiders buy together in 14 days | Live EDGAR Form 4 list + sliding-window cluster detector |
| 4 | **Money mule ring detector** | Graph detection of fraud rings, not single transactions | Pass-through mule scores + directed-cycle ring finder on a labelled **synthetic** dataset |
| 5 | **Earnings stress detector** | Did earnings "stress" predict the next move? | Market stress proxy (return/volume/vol around earnings) + transcript lexicon scorer; voice analysis optional |

## Run it

**Zero-install live server** (stdlib + pandas only):

```bash
python3 server.py                 # http://localhost:8000/?symbol=AAPL
PORT=9000 python3 server.py
```

**Streamlit app** (all five projects, editable inputs):

```bash
pip install -r requirements.txt
streamlit run app.py
```

**Tests** (offline-safe, no network):

```bash
pip install pytest
pytest tests/ -q
```

## Live data sources — all free, no keys

| Data | Source | Notes |
|---|---|---|
| Prices (OHLCV) | Yahoo chart API, Stooq CSV | Stooq can bot-block some IPs; Yahoo is primary there |
| Filings & revenue | SEC EDGAR (`company_tickers.json`, submissions, XBRL companyconcept) | Descriptive User-Agent header, no key |
| Official CPI | BLS Public API v2 | Unregistered (key-free) tier |
| Claude rewrite (optional) | Anthropic API | Only if `ANTHROPIC_API_KEY` is set; core works without it |

Every result carries a source label. Sample and synthetic data is always
labelled as such — **no live result is ever fabricated**.

## Deploy on Streamlit Cloud

1. Push this repo to GitHub (already done:
   https://github.com/risootooo/finance-ai-lab).
2. Go to https://share.streamlit.io → **New app** → pick
   `risootooo/finance-ai-lab`, branch `main`, main file `app.py`.
3. No secrets are required. Optionally add `ANTHROPIC_API_KEY` under
   *Settings → Secrets* to enable the Claude polish in Project 1.
4. Deploy — the app reads live data from Yahoo/EDGAR/BLS at runtime.

## Layout

```
app.py            Streamlit app (5 projects)
server.py         stdlib-only HTML server (same core results)
src/
  live_data.py    shared live-data layer (prices, EDGAR, BLS)
  bull_bear.py    Project 1    inflation.py  Project 2
  insider.py      Project 3    mule.py       Project 4
  earnings_stress.py           Project 5
tests/test_core.py
NOTES.md          full reel breakdown, algorithms, extensions
```

## Honest limitations

Real AML data isn't public, so Project 4 ships a labelled synthetic dataset
with planted rings (the detectors run unchanged on real exports). Project
5's core is a market-reaction stress proxy — full voice analysis
(Whisper/librosa/FinBERT) is an optional extra, documented in NOTES.md.
Project 3 lists live Form 4 filings; its transaction table is a labelled
sample pending automatic Form 4 XML parsing (extension in NOTES.md).

## License

MIT — see [LICENSE](LICENSE).

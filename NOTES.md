# NOTES — Full breakdown of the reel

**Source:** Instagram reel by **@darshcoded** (darsh) —
https://www.instagram.com/reel/Df7jPVGPf8U/
Caption (verified from the post): five finance + AI project ideas, each with
a named stack, and an offer of "the stack and resources for all five" to
anyone commenting "5". Hashtags: #finance #machinelearning #ai #datascience.

These notes are Samrat's study/build notes: for each project — what it does,
the reel's original stack, the stack actually used in this repo, where the
data comes from, how the algorithm works, and how to extend it.

---

## Shared live-data layer (`src/live_data.py`)

All five projects sit on one layer so data handling is written once:

| Need | Free source | Key? | Fallback |
|---|---|---|---|
| Daily prices / OHLCV | Yahoo chart API (`query1.finance.yahoo.com/v8/finance/chart/<SYM>`), Stooq daily CSV (`stooq.com/q/d/l/?s=<sym>.us&i=d`) | No | Deterministic SAMPLE series, labelled |
| Company lookup, filings list | SEC EDGAR `company_tickers.json`, `data.sec.gov/submissions/CIK….json` | No (descriptive User-Agent required) | Small built-in ticker map; filings panel reports unavailable |
| Revenue (XBRL) | EDGAR `api/xbrl/companyconcept/CIK…/us-gaap/<tag>.json` | No | Metric shown as unavailable |
| Official CPI | BLS Public Data API v2 (`api.bls.gov/publicAPI/v2/timeseries/data/<series>`) | No (unregistered tier) | Labelled sample CPI points |
| Earnings dates | User-supplied; app offers quarterly *hints* only | — | Hints are never presented as confirmed dates |

Rules enforced in code: every result carries a source label; sample and
synthetic data is always labelled; no number is ever invented.

---

## 1 · Bull vs Bear AI debate

- **What it does:** Two AI agents argue for and against a stock using its
  real SEC filings; a third agent judges who won.
- **Reel's stack:** Python, Claude API, SEC EDGAR API, yfinance, Streamlit.
- **Our stack:** Python, EDGAR (filings + XBRL revenue), Yahoo/Stooq prices
  via stdlib urllib + pandas, Streamlit. Claude is an *optional* polish
  step (`ANTHROPIC_API_KEY`), yfinance is an optional dependency.
- **How the algorithm works:** `compute_metrics()` derives last close,
  1/3/6-month returns, 30-day annualised volatility, distance from the
  52-week high, 50-vs-200-day trend, max drawdown, and YoY revenue growth
  from the latest 10-K XBRL. The bull and bear agents each convert the
  metrics that support their side into cited arguments — every sentence
  contains the actual number. The judge is a transparent points model
  (momentum ±2, trend ±1, revenue ±1.5, high-proximity ±0.5, extreme
  volatility −0.5), so the verdict is auditable, not vibes.
- **Extensions:** pull actual 10-K risk-factor / MD&A text from EDGAR and
  ground each argument in a quoted filing excerpt; add a valuation agent
  (P/E vs sector from XBRL); keep a judge scoreboard across tickers.

## 2 · Personal inflation tracker

- **What it does:** Scan your grocery receipts to find your *real*
  inflation rate and compare it with official CPI.
- **Reel's stack:** Python, Tesseract OCR, pandas, BLS API, Streamlit.
- **Our stack:** pandas core on receipt tables / manual entry; BLS CPI
  (key-free) for the official line; Tesseract OCR is an optional extra
  (`ocr_receipt()`, needs `pytesseract` + Pillow installed).
- **How the algorithm works:** Personal inflation is the spend-weighted
  average price change of your own basket:
  `Σ(spendᵢ × Δpriceᵢ) / Σ(spendᵢ)`. It also reports the extra monthly cost
  in currency, a per-category breakdown (food / shelter / energy…), the
  fastest riser, and the gap vs official CPI YoY for the chosen BLS series
  (default: Food at home, `CUSR0000SAF1`). `receipts_from_prices()` converts
  two dated receipts (price_then / price_now × qty) into the basket shape.
- **Extensions:** store monthly receipt snapshots and plot your inflation
  over time; category-map items automatically; add an India CPI series
  (MoSPI) alongside BLS for an INR basket.

## 3 · Insider cluster-buy radar

- **What it does:** Alerts when several executives at one company buy their
  own stock at the same time — a cluster, not a lone trade.
- **Reel's stack:** Python, SEC EDGAR API, pandas, PostgreSQL, Streamlit.
- **Our stack:** EDGAR submissions API for the live Form 4 filing list;
  pandas cluster detection; PostgreSQL is optional storage only.
- **How the algorithm works:** `detect_clusters()` filters to open-market
  purchases (Form 4 transaction code `P`), then slides a 14-day window
  (configurable) over the trades. A window with ≥ 3 distinct insiders
  (configurable) and a minimum total value fires a **CLUSTER BUY** signal
  with the insiders, share count and dollar value. Sales and lone buys do
  not fire — that selectivity is the whole point of the signal.
- **Extensions:** parse Form 4 XML filings from EDGAR to fill the
  transaction table automatically; backtest cluster signals vs the
  following 90-day return using the price layer; email/Telegram alerts.

## 4 · Money mule ring detector

- **What it does:** Maps money moving between accounts as a network to
  catch whole fraud rings, not single transactions.
- **Reel's stack:** Python, NetworkX, PyTorch Geometric, Neo4j.
- **Our stack:** Pure-python graph algorithms (networkx used if installed);
  no torch, no Neo4j server needed. GNN scoring is an extension, not a
  requirement.
- **Data — honestly:** real AML transaction data is not public. The dataset
  here is **SYNTHETIC** (fixed seed) with two planted rings and known
  ground truth, so detection quality is measurable. The detectors run
  unchanged on any real export with `src, dst, amount, timestamp`.
- **How the algorithm works:** (a) *Mule score* per account =
  0.7 × pass-through ratio (sent ÷ received, capped at 1) + 0.3 × sender
  fan-in — the classic "many in, most forwarded on" pattern, gated to
  accounts receiving > 1,000. (b) *Rings*: directed cycles of length 3–5
  found by bounded DFS with canonical-start pruning — money returning to
  its origin through intermediaries is a layering signature.
- **Extensions:** time-windowed pass-through (forwarded within 24h scores
  higher); PyTorch Geometric GNN trained on the synthetic generator with
  varying ring shapes; Neo4j export for visual investigation.

## 5 · Earnings call stress detector

- **What it does:** Scores how nervous CEOs sound on earnings calls and
  checks whether it predicted the stock's next move.
- **Reel's stack:** Python, Whisper, librosa, FinBERT, yfinance.
- **Our stack:** A market-based stress *proxy* that runs today on free
  prices, plus a lexicon sentiment scorer for transcript text the user
  supplies. Whisper/librosa audio analysis and FinBERT are optional
  extras behind the same interfaces — they need call audio and heavy
  models, so they are not faked.
- **How the algorithm works:** For each earnings date, in the [−1, +5]
  session window: absolute event return, volume spike vs the prior
  30-day average, and realised-volatility jump combine into a 0–100
  stress score. The test of the reel's claim is the follow-through column:
  the next 20 sessions' return, and whether high stress (≥ 50) actually
  preceded a fall. `transcript_sentiment()` scores supplied text with a
  finance stress lexicon (miss / headwinds / weak / challenging…) vs a
  confidence lexicon (beat / strong / record / raised…).
- **Extensions:** real earnings dates from EDGAR 8-K exhibits; Whisper
  transcription + librosa pitch/jitter features on public call audio;
  FinBERT replacing the lexicon scorer; a proper event study across an
  index universe with significance tests.

---

## Honest limitations

- Price history is end-of-day only; no intraday, options or fundamentals
  beyond EDGAR XBRL revenue.
- Stooq may bot-block some IPs (it does from some datacenters) — Yahoo is
  the working primary there; both are implemented.
- The insider transaction table ships as a labelled SAMPLE; live Form 4
  *filings* are listed from EDGAR, but automatic XML parsing of each
  filing's trades is an extension (see Project 3).
- The mule dataset is synthetic by necessity — real AML data is not public.
- The earnings "stress" core is a market-reaction proxy, not voice
  analysis; the notes above say exactly where the reel's version differs.

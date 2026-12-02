"""Data tools for the Stock Analyst crew (fundamental, technical, news).

Each CrewAI tool returns compact text so free-tier LLM token limits are respected.
The plain-python helpers (fetch_*) are also reused by the Streamlit UI for charts.
"""
from __future__ import annotations

import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime

import pandas as pd
import requests
import yfinance as yf
from crewai.tools import tool


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _fmt(v, pct=False, big=False, nd=2):
    """Format numbers safely."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "n/a"
    try:
        if pct:
            return f"{float(v) * 100:.{nd}f}%"
        if big:
            v = float(v)
            for unit, div in (("T", 1e12), ("B", 1e9), ("M", 1e6)):
                if abs(v) >= div:
                    return f"{v / div:.2f}{unit}"
            return f"{v:,.0f}"
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def fetch_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
    if df is None or df.empty:
        raise ValueError(f"No price data for '{ticker}'. Check the symbol (NSE: RELIANCE.NS, BSE: RELIANCE.BO).")
    return df


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """SMA/EMA, RSI(14), MACD, Bollinger(20,2), ATR(14) - no external TA lib needed."""
    d = df.copy()
    c, h, l = d["Close"], d["High"], d["Low"]
    for n in (20, 50, 200):
        d[f"SMA{n}"] = c.rolling(n).mean()
    d["EMA12"] = c.ewm(span=12, adjust=False).mean()
    d["EMA26"] = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = d["EMA12"] - d["EMA26"]
    d["MACD_SIGNAL"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_HIST"] = d["MACD"] - d["MACD_SIGNAL"]
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, pd.NA)
    d["RSI14"] = 100 - (100 / (1 + rs))
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d["BB_UP"], d["BB_LOW"] = mid + 2 * sd, mid - 2 * sd
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    return d


# ----------------------------------------------------------------------------
# TOOL 1: fundamentals
# ----------------------------------------------------------------------------
@tool("Fundamental Data Tool")
def fundamental_data(ticker: str) -> str:
    """Fetch fundamental data for a stock ticker (valuation, profitability, growth,
    balance sheet, cash flow, analyst targets). Input: Yahoo Finance ticker e.g. 'AAPL' or 'TCS.NS'."""
    try:
        t = yf.Ticker(ticker)
        i = t.info or {}
        if not i or not (i.get("longName") or i.get("shortName")):
            return f"No fundamental data found for {ticker}."
        lines = [
            f"Company: {i.get('longName') or i.get('shortName')} | Sector: {i.get('sector')} | Industry: {i.get('industry')}",
            f"Currency: {i.get('currency')} | Price: {_fmt(i.get('currentPrice') or i.get('regularMarketPrice'))} | Market cap: {_fmt(i.get('marketCap'), big=True)}",
            f"52w range: {_fmt(i.get('fiftyTwoWeekLow'))} - {_fmt(i.get('fiftyTwoWeekHigh'))}",
            "-- Valuation --",
            f"Trailing P/E: {_fmt(i.get('trailingPE'))} | Forward P/E: {_fmt(i.get('forwardPE'))} | PEG: {_fmt(i.get('pegRatio') or i.get('trailingPegRatio'))}",
            f"P/B: {_fmt(i.get('priceToBook'))} | P/S: {_fmt(i.get('priceToSalesTrailing12Months'))} | EV/EBITDA: {_fmt(i.get('enterpriseToEbitda'))}",
            f"Dividend yield: {_fmt(i.get('dividendYield'), nd=2) if (i.get('dividendYield') or 0) > 1 else _fmt(i.get('dividendYield'), pct=True)} | Payout ratio: {_fmt(i.get('payoutRatio'), pct=True)}",
            "-- Profitability & growth --",
            f"Gross margin: {_fmt(i.get('grossMargins'), pct=True)} | Operating margin: {_fmt(i.get('operatingMargins'), pct=True)} | Net margin: {_fmt(i.get('profitMargins'), pct=True)}",
            f"ROE: {_fmt(i.get('returnOnEquity'), pct=True)} | ROA: {_fmt(i.get('returnOnAssets'), pct=True)}",
            f"Revenue growth (yoy): {_fmt(i.get('revenueGrowth'), pct=True)} | Earnings growth (yoy): {_fmt(i.get('earningsGrowth'), pct=True)}",
            f"EPS trailing: {_fmt(i.get('trailingEps'))} | EPS forward: {_fmt(i.get('forwardEps'))}",
            "-- Balance sheet & cash --",
            f"Debt/Equity: {_fmt(i.get('debtToEquity'))} | Current ratio: {_fmt(i.get('currentRatio'))} | Total cash: {_fmt(i.get('totalCash'), big=True)} | Total debt: {_fmt(i.get('totalDebt'), big=True)}",
            f"Free cash flow: {_fmt(i.get('freeCashflow'), big=True)} | Operating cash flow: {_fmt(i.get('operatingCashflow'), big=True)}",
            "-- Street view --",
            f"Analyst rating: {i.get('recommendationKey')} ({i.get('numberOfAnalystOpinions')} analysts) | Mean target: {_fmt(i.get('targetMeanPrice'))} (low {_fmt(i.get('targetLowPrice'))}, high {_fmt(i.get('targetHighPrice'))})",
            f"Beta: {_fmt(i.get('beta'))}",
        ]
        # multi-year trend from income statement
        try:
            inc = t.income_stmt
            if inc is not None and not inc.empty:
                rows = []
                for label in ("Total Revenue", "Net Income", "Operating Income"):
                    if label in inc.index:
                        s = inc.loc[label].dropna().iloc[:4]
                        rows.append(f"{label}: " + ", ".join(f"{d.year}={_fmt(v, big=True)}" for d, v in s.items()))
                if rows:
                    lines += ["-- Annual trend (latest first) --"] + rows
        except Exception:
            pass
        return "\n".join(lines)
    except Exception as e:  # noqa: BLE001
        return f"Error fetching fundamentals for {ticker}: {e}"


# ----------------------------------------------------------------------------
# TOOL 2: technicals
# ----------------------------------------------------------------------------
@tool("Technical Indicator Tool")
def technical_data(ticker: str) -> str:
    """Compute technical indicators for a stock ticker from 2 years of daily prices:
    trend (SMA20/50/200), RSI, MACD, Bollinger Bands, ATR, volume, support/resistance, returns.
    Input: Yahoo Finance ticker e.g. 'AAPL' or 'INFY.NS'."""
    try:
        d = add_indicators(fetch_history(ticker))
        r, p = d.iloc[-1], d.iloc[-2]
        price = r["Close"]

        def vs(ma):
            return "above" if price > r[ma] else "below"

        cross = "none recent"
        recent = d.iloc[-30:]
        if len(d) > 200:
            diff = (recent["SMA50"] - recent["SMA200"]).dropna()
            if len(diff) > 1 and diff.iloc[0] < 0 < diff.iloc[-1]:
                cross = "GOLDEN CROSS (SMA50 over SMA200) in last 30 sessions"
            elif len(diff) > 1 and diff.iloc[0] > 0 > diff.iloc[-1]:
                cross = "DEATH CROSS (SMA50 under SMA200) in last 30 sessions"

        def ret(n):
            return f"{(price / d['Close'].iloc[-n - 1] - 1) * 100:.1f}%" if len(d) > n else "n/a"

        rsi = r["RSI14"]
        rsi_state = "overbought (>70)" if rsi > 70 else "oversold (<30)" if rsi < 30 else "neutral"
        macd_state = "bullish (MACD above signal)" if r["MACD"] > r["MACD_SIGNAL"] else "bearish (MACD below signal)"
        hist_dir = "rising" if r["MACD_HIST"] > p["MACD_HIST"] else "falling"
        bb_pos = (price - r["BB_LOW"]) / (r["BB_UP"] - r["BB_LOW"]) if r["BB_UP"] != r["BB_LOW"] else 0.5
        vol_ratio = d["Volume"].iloc[-1] / d["Volume"].rolling(20).mean().iloc[-1]
        sup20, res20 = d["Low"].iloc[-20:].min(), d["High"].iloc[-20:].max()
        sup60, res60 = d["Low"].iloc[-60:].min(), d["High"].iloc[-60:].max()
        hi52, lo52 = d["High"].iloc[-252:].max(), d["Low"].iloc[-252:].min()

        return "\n".join([
            f"As of {d.index[-1].date()} | Close: {price:.2f}",
            f"Trend: price {vs('SMA20')} SMA20 ({r['SMA20']:.2f}), {vs('SMA50')} SMA50 ({r['SMA50']:.2f}), {vs('SMA200')} SMA200 ({_fmt(r['SMA200'])})",
            f"MA cross: {cross}",
            f"RSI(14): {rsi:.1f} -> {rsi_state}",
            f"MACD: {r['MACD']:.3f} vs signal {r['MACD_SIGNAL']:.3f} -> {macd_state}; histogram {hist_dir}",
            f"Bollinger(20,2): upper {r['BB_UP']:.2f}, lower {r['BB_LOW']:.2f}; price at {bb_pos * 100:.0f}% of band",
            f"ATR(14): {r['ATR14']:.2f} ({r['ATR14'] / price * 100:.1f}% of price) -> volatility gauge",
            f"Volume vs 20d avg: {vol_ratio:.2f}x",
            f"Support (20d/60d): {sup20:.2f} / {sup60:.2f} | Resistance (20d/60d): {res20:.2f} / {res60:.2f}",
            f"52w high/low: {hi52:.2f} / {lo52:.2f} (price is {(price / hi52 - 1) * 100:.1f}% from high)",
            f"Returns: 1w {ret(5)}, 1m {ret(21)}, 3m {ret(63)}, 6m {ret(126)}, 1y {ret(252)}",
        ])
    except Exception as e:  # noqa: BLE001
        return f"Error computing technicals for {ticker}: {e}"


# ----------------------------------------------------------------------------
# TOOL 3: news
# ----------------------------------------------------------------------------
def fetch_news(ticker: str, company: str | None = None, limit: int = 12) -> list[dict]:
    """Combine Yahoo Finance news + Google News RSS. Returns [{title, source, date, summary, link}]."""
    items: list[dict] = []
    # Yahoo (new + legacy schema)
    try:
        for n in (yf.Ticker(ticker).news or [])[:limit]:
            c = n.get("content", n)
            title = c.get("title")
            if not title:
                continue
            link = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or ""
            items.append({
                "title": title,
                "source": (c.get("provider") or {}).get("displayName") or c.get("publisher") or "Yahoo Finance",
                "date": c.get("pubDate") or c.get("providerPublishTime") or "",
                "summary": (c.get("summary") or "")[:300],
                "link": link,
            })
    except Exception:
        pass
    # Google News RSS (no key needed)
    try:
        q = urllib.parse.quote(f'{company or ticker} stock')
        url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        root = ET.fromstring(resp.content)
        for it in root.iterfind(".//item"):
            if len(items) >= limit * 2:
                break
            items.append({
                "title": (it.findtext("title") or "").strip(),
                "source": (it.findtext("source") or "Google News"),
                "date": it.findtext("pubDate") or "",
                "summary": "",
                "link": it.findtext("link") or "",
            })
    except Exception:
        pass
    # de-dupe by title
    seen, out = set(), []
    for it in items:
        k = it["title"].lower()[:80]
        if k and k not in seen:
            seen.add(k)
            out.append(it)
    return out[: limit + 6]


@tool("Market News Tool")
def market_news(ticker: str) -> str:
    """Fetch the latest news headlines (Yahoo Finance + Google News) for a stock ticker.
    Input: Yahoo Finance ticker e.g. 'AAPL' or 'HDFCBANK.NS'."""
    try:
        try:
            name = yf.Ticker(ticker).info.get("shortName")
        except Exception:
            name = None
        news = fetch_news(ticker, name)
        if not news:
            return f"No recent news found for {ticker}."
        return f"Latest news for {name or ticker} (fetched {datetime.utcnow():%Y-%m-%d %H:%M} UTC):\n" + "\n".join(
            f"{k}. [{n['date']}] {n['title']} ({n['source']})" + (f" - {n['summary']}" if n["summary"] else "")
            for k, n in enumerate(news, 1)
        )
    except Exception as e:  # noqa: BLE001
        return f"Error fetching news for {ticker}: {e}"


# ----------------------------------------------------------------------------
# Symbol search (autocomplete): company name -> Yahoo ticker
# ----------------------------------------------------------------------------
_SEARCH_URL = "https://query2.finance.yahoo.com/v1/finance/search"


def search_symbols(query: str, limit: int = 10) -> list[tuple[str, str]]:
    """Return [(label, symbol)] for a partial company name or ticker. Works for NSE/BSE/US/etc."""
    query = (query or "").strip()
    if len(query) < 2:
        return []
    quotes: list[dict] = []
    try:
        quotes = yf.Search(query, max_results=limit, news_count=0).quotes or []
    except Exception:
        quotes = []
    if not quotes:  # fallback: direct call
        try:
            r = requests.get(_SEARCH_URL, params={"q": query, "quotesCount": limit, "newsCount": 0},
                             headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            quotes = r.json().get("quotes", [])
        except Exception:
            quotes = []
    out, seen = [], set()
    for q in quotes:
        sym = q.get("symbol")
        if not sym or sym in seen or q.get("quoteType") not in ("EQUITY", "ETF", "INDEX", None):
            continue
        seen.add(sym)
        name = q.get("longname") or q.get("shortname") or sym
        out.append((f"{name}  ·  {sym}  ·  {q.get('exchDisp') or q.get('exchange') or ''}".strip(" ·"), sym))
    # always allow using the typed text itself as a raw ticker
    raw = query.upper().replace(" ", "")
    if raw not in seen:
        out.append((f"Use \"{raw}\" as typed", raw))
    return out

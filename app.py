import time
from datetime import datetime
import pandas as pd
import yfinance as yf
import streamlit as st
import requests
from openai import OpenAI
import numpy as np

# ==============================
# MarketAux API Key
# ==============================
MARKETTAUX_API_KEY = "Q3TCwEJHhkRvNy1RsqE2Py7NC5n5QNdKmloJhhg0"
# OpenAI API Key
OPENAI_API_KEY = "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"
client = OpenAI(api_key=OPENAI_API_KEY)

# ----------------------------
# Settings
# ----------------------------
st.set_page_config(page_title="Macro Dashboard", layout="wide")

# Put your MarketAux API key here (temporary).
# Later we can move this into Streamlit Secrets so it’s not in your code.


# Your watchlist
TICKERS = ["BTC-USD", "BABA", "BIDU", "DJT", "EEM", "XBI", "QTUM", "FXI", "KWEB"]

# ----------------------------
# Helpers
# ----------------------------
# =========================
# Opportunities (Growth Score)
# =========================

@st.cache_data(ttl=60*30)  # cache for 30 minutes
def fetch_stock_snapshot(ticker: str) -> dict:
    
    """
    Pull basic pricing + fundamentals + analyst target fields (when available) from yfinance.
    Many ETFs/crypto won't have targets/growth fields — that's OK.
    """
    t = yf.Ticker(ticker)
    try:
        info = t.get_info()
    except Exception:
        info = {}

    price = info.get("currentPrice") or info.get("regularMarketPrice")
    target = info.get("targetMeanPrice")
    rev_g = info.get("revenueGrowth")      # e.g., 0.12 for +12%
    earn_g = info.get("earningsGrowth")    # e.g., 0.18 for +18%

    return {
        "ticker": ticker,
        "price": price,
        "targetMeanPrice": target,
        "revenueGrowth": rev_g,
        "earningsGrowth": earn_g,
    }


def build_opportunity_table(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for tk in tickers:
        snap = fetch_stock_snapshot(tk)
        price = snap["price"]
        target = snap["targetMeanPrice"]

        upside = None
        if price and target and price != 0:
            upside = (target / price) - 1

        rows.append({
            "Ticker": tk,
            "Price": float(price) if price else None,
            "Analyst Upside": float(upside) if upside is not None else None,
            "Revenue Growth": float(snap["revenueGrowth"]) if snap["revenueGrowth"] is not None else None,
            "Earnings Growth": float(snap["earningsGrowth"]) if snap["earningsGrowth"] is not None else None,
        })

    df = pd.DataFrame(rows)

    def zscore(col):
        s = df[col].copy()
        if s.notna().sum() == 0:
            return pd.Series([0]*len(df))
        med = s.median(skipna=True)
        s = s.fillna(med)
        std = s.std(ddof=0)
        if std == 0 or np.isnan(std):
            return pd.Series([0]*len(df))
        return (s - s.mean()) / std

    df["z_upside"] = zscore("Analyst Upside")
    df["z_rev"]    = zscore("Revenue Growth")
    df["z_earn"]   = zscore("Earnings Growth")

    return df


def make_reasoning_row(r) -> str:
    parts = []
    if pd.notna(r["Analyst Upside"]):
        parts.append(f"Analyst upside ~ {r['Analyst Upside']*100:.1f}% (target vs price).")
    if pd.notna(r["Revenue Growth"]):
        parts.append(f"Revenue growth ~ {r['Revenue Growth']*100:.1f}%.")
    if pd.notna(r["Earnings Growth"]):
        parts.append(f"Earnings growth ~ {r['Earnings Growth']*100:.1f}%.")

    if not parts:
        return "Limited fundamentals/targets available (common for ETFs/crypto)."
    return " ".join(parts)

def fmt_time(epoch_seconds: int) -> str:
    try:
        if not epoch_seconds:
            return ""
        return datetime.fromtimestamp(int(epoch_seconds)).strftime("%b %d, %I:%M %p")
    except Exception:
        return ""

def safe_dataframe(df_or_styler, **kwargs):
    """Render a dataframe/styler safely with Streamlit."""
    # Streamlit is moving away from use_container_width; 'width="stretch"' is the newer option.
    st.dataframe(df_or_styler, width="stretch", hide_index=True, **kwargs)

def color_change(val):
    """Green for positive, red for negative, gray for 0/blank."""
    try:
        v = float(val)
    except Exception:
        return ""
    if v > 0:
        return "color: green; font-weight: 700;"
    if v < 0:
        return "color: red; font-weight: 700;"
    return "color: gray;"

@st.cache_data(ttl=300)
def fetch_prices(tickers):
    rows = []
    for t in tickers:
        try:
            hist = yf.download(t, period="2d", interval="1d", progress=False)
            if hist is None or hist.empty or len(hist) < 1:
                rows.append({"Ticker": t, "Price": None, "Change": None, "Change %": None, "High": None, "Low": None})
                continue

            last = hist.iloc[-1]
            prev = hist.iloc[-2] if len(hist) >= 2 else hist.iloc[-1]

            price = float(last["Close"])
            change = price - float(prev["Close"])
            pct = (change / float(prev["Close"])) * 100 if float(prev["Close"]) != 0 else 0.0

            high = float(hist["High"].max()) if "High" in hist.columns else None
            low = float(hist["Low"].min()) if "Low" in hist.columns else None

            rows.append({
                "Ticker": t,
                "Price": round(price, 4),
                "Change": round(change, 4),
                "Change %": round(pct, 4),
                "High": round(high, 4) if high is not None else None,
                "Low": round(low, 4) if low is not None else None,
            })
        except Exception:
            rows.append({"Ticker": t, "Price": None, "Change": None, "Change %": None, "High": None, "Low": None})

    return pd.DataFrame(rows)

@st.cache_data(ttl=300)
def fetch_chart(ticker: str):
    try:
        hist = yf.download(ticker, period="5d", interval="1h", progress=False)
        if hist is None or hist.empty:
            return pd.Series(dtype="float64")
        return hist["Close"]
    except Exception:
        return pd.Series(dtype="float64")

@st.cache_data(ttl=300)
def fetch_news_marketaux(symbol: str, limit: int = 10):
    """
    Fetch news from MarketAux for a single symbol.
    """
    if not MARKETTAUX_KEY_OK():
        return []

    url = "https://api.marketaux.com/v1/news/all"
    params = {
        "api_token": MARKETTAUX_API_KEY,
        "symbols": symbol,
        "filter_entities": "true",
        "language": "en",
        "limit": limit,
    }

    try:
        r = requests.get(url, params=params, timeout=15)
        r.raise_for_status()
        data = r.json()
        return data.get("data", []) or []
    except Exception:
        return []

@st.cache_data(ttl=300)
def fetch_headlines_across_watchlist(tickers, per_ticker: int = 3):
    """
    Pull a few headlines per ticker and flatten into one list.
    """
    all_items = []
    for t in tickers:
        items = fetch_news_marketaux(t, limit=per_ticker)
        for it in items:
            all_items.append((t, it))
    return all_items

def MARKETTAUX_KEY_OK():
    return isinstance(MARKETTAUX_API_KEY, str) and len(MARKETTAUX_API_KEY.strip()) > 10 and "PASTE_YOUR" not in MARKETTAUX_API_KEY

def render_news_item(item):
    """
    MarketAux item keys typically include:
    title, url, source, published_at, snippet, etc.
    """
    title = item.get("title") or "Untitled"
    link = item.get("url") or ""
    source = (item.get("source") or "").strip()
    published_at = item.get("published_at") or ""

    when = ""
    try:
        if published_at:
            # Example format: 2026-01-07T18:00:00Z
            dt = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            when = dt.strftime("%b %d, %I:%M %p")
    except Exception:
        when = published_at

    if link:
        st.markdown(f"- **[{title}]({link})**")
    else:
        st.markdown(f"- **{title}**")

    meta_parts = [p for p in [source, when] if p]
    if meta_parts:
        st.caption(" • ".join(meta_parts))

# ----------------------------
# UI
# ----------------------------
st.title("Macro Dashboard")
st.caption("Live-ish prices via Yahoo Finance • News via MarketAux")

tab_dashboard, tab_news, tab_matters, tab_opps, tab_ai = st.tabs(["Dashboard", "News", "What matters today", "Opportunities", "chat"])



# ----------------------------
# Dashboard tab
# ----------------------------
with tab_dashboard:
    st.subheader("Market Watchlist")

    if st.button("Refresh Prices"):
        st.cache_data.clear()

    df = fetch_prices(TICKERS)

    # Apply colors (newer method is Styler.map instead of applymap)
    if "Change" in df.columns and "Change %" in df.columns:
        styled = df.style.map(color_change, subset=["Change", "Change %"])
        safe_dataframe(styled)
    else:
        safe_dataframe(df)

    st.divider()
    st.subheader("Quick Chart")

    selected = st.selectbox("Choose a ticker", TICKERS, key="chart_ticker")
    series = fetch_chart(selected)

    if series is None or len(series) == 0:
        st.info("No chart data returned right now.")
    else:
        st.line_chart(series)

# ----------------------------
# News tab
# ----------------------------
with tab_news:
    st.subheader("Ticker News")

    if not MARKETTAUX_KEY_OK():
        st.warning("Your MarketAux key is not set yet. Paste your key at the top where it says PASTE_YOUR_MARKETAUX_KEY_HERE.")
    else:
        t = st.selectbox("Select a ticker", TICKERS, key="news_ticker")

        if st.button("Refresh News"):
            st.cache_data.clear()

        news_items = fetch_news_marketaux(t, limit=12)

        if not news_items:
            st.info("No news returned for this ticker right now.")
        else:
            for item in news_items:
                render_news_item(item)

        st.divider()
        st.subheader("Latest headlines across your watchlist")

        headlines = fetch_headlines_across_watchlist(TICKERS, per_ticker=2)

        if not headlines:
            st.info("No headlines returned across the watchlist right now.")
        else:
            for sym, item in headlines[:20]:
                title = item.get("title") or "Untitled"
                link = item.get("url") or ""
                if link:
                    st.markdown(f"- **{sym}:** [{title}]({link})")
                else:
                    st.markdown(f"- **{sym}:** {title}")

# ----------------------------
# What matters today tab
# ----------------------------
with tab_matters:
    st.subheader("What matters today")

    df = fetch_prices(TICKERS)

    if "Change %" not in df.columns:
        st.info("No Change % column available yet.")
    else:
        hits = df.dropna(subset=["Change %"]).copy()
        hits["Abs %"] = hits["Change %"].abs()
        hits = hits.sort_values("Abs %", ascending=False)

        left, right = st.columns(2)

        with left:
            st.markdown("### 🚀 Top movers")
            top = hits.sort_values("Change %", ascending=False).head(5).drop(columns=["Abs %"], errors="ignore")
            safe_dataframe(top)

        with right:
            st.markdown("### 🧊 Laggards")
            lag = hits.sort_values("Change %", ascending=True).head(5).drop(columns=["Abs %"], errors="ignore")
            safe_dataframe(lag)

        st.divider()
        st.markdown("### Alerts")
        alert_threshold = st.slider("Alert threshold (absolute % move)", 0.5, 10.0, 3.0, 0.5)

        flagged = hits[hits["Abs %"] >= alert_threshold]

        if flagged.empty:
            st.success("No tickers crossed the alert threshold.")
        else:
            st.warning(f"{len(flagged)} ticker(s) crossed the threshold.")
            show_cols = ["Ticker", "Price", "Change", "Change %", "High", "Low"]
            safe_dataframe(flagged[show_cols].drop(columns=["High", "Low"], errors="ignore"))

            for _, row in flagged.iterrows():
                try:
                    st.toast(f"{row['Ticker']} moved {row['Change %']}% today", icon="⚠️")
                except Exception:
                    pass
# -----------------------------
# AI Opportunity Scanner
# -----------------------------
st.divider()
st.markdown("## 🤖 AI Opportunity Scanner")

df = fetch_prices(TICKERS)

if "Change %" not in df.columns:
    st.info("Not enough data yet to rank opportunities.")
else:
    scored = df.copy()

    # Simple scoring model (we will improve this later)
    scored["Score"] = (
        scored["Change %"].fillna(0).abs() * 0.4 +
        (scored["High"] - scored["Low"]) / scored["Price"] * 100 * 0.6
    )

    ranked = scored.sort_values("Score", ascending=False)

    st.markdown("### 🔥 Top Opportunities (Volatility + Movement)")

    show_cols = ["Ticker", "Price", "Change %", "High", "Low", "Score"]
    safe_dataframe(ranked[show_cols].head(5))
# ============================
# AI Assistant Tab
# ============================

with tab_ai:
    st.subheader("🤖 Market AI Assistant")

    df = fetch_prices(TICKERS)

    st.write("Ask anything about your market, tickers, or what's happening today:")

    user_question = st.text_input("Your question:")

    if user_question:
        with st.spinner("Thinking..."):

            # Prepare context for AI
            snapshot = df[["Ticker", "Price", "Change %"]].to_string(index=False)

            prompt = f"""
You are a financial market assistant.

Here is the current market snapshot:

{snapshot}

User question:
{user_question}

Explain clearly and simply.
"""

            try:
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": "You are a helpful financial markets assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3
                )

                answer = response.choices[0].message.content
                st.markdown("### 🧠 AI Answer")
                st.write(answer)

            except Exception as e:
                st.error(f"AI error: {e}")

    st.caption("Scoring = volatility + magnitude of move. This will evolve into fundamentals + growth + AI.")

    st.caption("Next upgrade: we can add AI summaries + push alerts, but that requires a deploy + notification service.")

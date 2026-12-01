"""Stock valuation backend: pulls EPS, growth estimates and historical P/E from Yahoo Finance."""

import math
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Stock Valuation")

STATIC_DIR = Path(__file__).parent / "static"
CACHE: dict[str, tuple[float, dict]] = {}
CACHE_TTL = 600  # seconds — avoid hammering Yahoo (rate limits)


def num(x):
    """Coerce to float, mapping NaN/inf/garbage to None."""
    try:
        if x is None:
            return None
        f = float(x)
        return None if math.isnan(f) or math.isinf(f) else f
    except (TypeError, ValueError):
        return None


def pct(x):
    """Yahoo returns growth as a fraction (0.135) -> percent (13.5)."""
    v = num(x)
    return None if v is None else round(v * 100, 2)


def get_nongaap_eps_ttm(t: yf.Ticker) -> float | None:
    """Sum of the last 4 quarters' adjusted ("normalized" / street) EPS.

    Yahoo's epsActual is the figure analysts compare to estimates, i.e. non-GAAP.
    """
    try:
        df = t.earnings_history
        if df is not None and not df.empty and "epsActual" in df.columns:
            s = df.sort_index()["epsActual"].dropna()
            if len(s) >= 4:
                return round(float(s.iloc[-4:].sum()), 2)
    except Exception:
        pass
    try:  # fallback: earnings calendar, newest first, future rows have NaN
        ed = t.earnings_dates
        s = ed["Reported EPS"].dropna()
        if len(s) >= 4:
            return round(float(s.iloc[:4].sum()), 2)
    except Exception:
        pass
    return None


def get_growth_estimates(t: yf.Ticker) -> dict:
    out = {}
    try:
        df = t.growth_estimates
        if df is None or df.empty:
            return out
        col = "stockTrend" if "stockTrend" in df.columns else df.columns[0]
        for key in ["0q", "+1q", "0y", "+1y", "+5y", "-5y"]:
            if key in df.index:
                out[key] = pct(df.loc[key, col])
    except Exception:
        pass
    return out


def get_earnings_estimates(t: yf.Ticker) -> list[dict]:
    rows = []
    try:
        df = t.earnings_estimate
        if df is None or df.empty:
            return rows
        labels = {"0q": "Current Qtr", "+1q": "Next Qtr", "0y": "Current Year", "+1y": "Next Year"}
        for key, label in labels.items():
            if key not in df.index:
                continue
            r = df.loc[key]
            rows.append({
                "period": label,
                "avg": num(r.get("avg")),
                "low": num(r.get("low")),
                "high": num(r.get("high")),
                "year_ago": num(r.get("yearAgoEps")),
                "analysts": num(r.get("numberOfAnalysts")),
                "growth": pct(r.get("growth")),
            })
    except Exception:
        pass
    return rows


def get_annual_eps(t: yf.Ticker) -> list[tuple[pd.Timestamp, float]]:
    """Annual diluted EPS from the income statement, oldest first."""
    try:
        df = t.income_stmt
        for row in ("Diluted EPS", "Basic EPS"):
            if df is not None and row in df.index:
                s = df.loc[row].dropna()
                pairs = [(pd.Timestamp(d).tz_localize(None), float(v)) for d, v in s.items()]
                return sorted(pairs, key=lambda p: p[0])
    except Exception:
        pass
    return []


def get_historical_pe(t: yf.Ticker, annual_eps) -> list[dict]:
    """P/E at each fiscal year end = closing price that day / that year's EPS."""
    if not annual_eps:
        return []
    try:
        close = t.history(period="10y", auto_adjust=False)["Close"]
        close.index = close.index.tz_localize(None)
    except Exception:
        return []
    rows = []
    for d, eps in annual_eps:
        before = close[close.index <= d]
        if before.empty:
            continue
        price = float(before.iloc[-1])
        rows.append({
            "date": d.strftime("%Y-%m-%d"),
            "eps": round(eps, 2),
            "price": round(price, 2),
            "pe": round(price / eps, 2) if eps > 0 else None,
        })
    return rows


def eps_cagr(annual_eps) -> float | None:
    if len(annual_eps) < 2:
        return None
    (d0, e0), (d1, e1) = annual_eps[0], annual_eps[-1]
    years = (d1 - d0).days / 365.25
    if e0 <= 0 or e1 <= 0 or years <= 0:
        return None
    return round(((e1 / e0) ** (1 / years) - 1) * 100, 2)


def fetch(ticker: str) -> dict:
    t = yf.Ticker(ticker)
    try:
        info = t.info or {}
    except Exception as e:
        raise HTTPException(502, f"Yahoo Finance request failed: {e}")

    price = num(info.get("currentPrice")) or num(info.get("regularMarketPrice"))
    if price is None:
        try:
            price = num(t.fast_info.get("lastPrice"))
        except Exception:
            pass
    if price is None and not info.get("shortName"):
        raise HTTPException(404, f"Ticker '{ticker}' not found")

    annual = get_annual_eps(t)
    growth = get_growth_estimates(t)
    hist_pe = get_historical_pe(t, annual)
    pes = [r["pe"] for r in hist_pe if r["pe"]]
    eps_gaap = num(info.get("trailingEps"))
    eps_ng = get_nongaap_eps_ttm(t)

    def pe_of(eps):
        return round(price / eps, 2) if price and eps and eps > 0 else None

    return {
        "ticker": ticker,
        "name": info.get("longName") or info.get("shortName") or ticker,
        "currency": info.get("currency", "USD"),
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "price": price,
        "market_cap": num(info.get("marketCap")),
        "eps_ttm": eps_gaap,                      # GAAP
        "eps_nongaap_ttm": eps_ng,
        "eps_forward": num(info.get("forwardEps")),
        "pe_ttm": pe_of(eps_gaap) or num(info.get("trailingPE")),  # GAAP
        "pe_nongaap_ttm": pe_of(eps_ng),
        "pe_forward": num(info.get("forwardPE")),
        "growth": {
            "next_5y": growth.get("+5y"),
            "past_5y": growth.get("-5y"),
            "current_year": growth.get("0y"),
            "next_year": growth.get("+1y"),
            "eps_cagr_hist": eps_cagr(annual),
        },
        "earnings_estimates": get_earnings_estimates(t),
        "historical_pe": hist_pe,
        "pe_stats": {
            "min": min(pes) if pes else None,
            "max": max(pes) if pes else None,
            "avg": round(sum(pes) / len(pes), 2) if pes else None,
        },
        "fetched_at": int(time.time()),
    }


@app.get("/api/stock/{ticker}")
def stock(ticker: str, refresh: bool = False):
    ticker = ticker.strip().upper()
    if not ticker or len(ticker) > 15:
        raise HTTPException(400, "Invalid ticker")
    hit = CACHE.get(ticker)
    if hit and not refresh and time.time() - hit[0] < CACHE_TTL:
        return hit[1]
    data = fetch(ticker)
    CACHE[ticker] = (time.time(), data)
    return data


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

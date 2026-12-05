"""Stock valuation backend (Yahoo Finance): EPS, growth estimates, historical P/E,
and the statement history (revenue, net income, cash flow) behind the DCF models."""

import math
import time
from pathlib import Path

import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import sec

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


def get_close(t: yf.Ticker) -> pd.Series | None:
    """Daily close, split-adjusted (not dividend-adjusted), tz-naive index."""
    try:
        close = t.history(period="max", auto_adjust=False)["Close"]  # SEC history can go back ~20y
        close.index = close.index.tz_localize(None)
        return close
    except Exception:
        return None


def close_on(close: pd.Series | None, d: pd.Timestamp) -> float | None:
    if close is None:
        return None
    before = close[close.index <= d]
    return float(before.iloc[-1]) if not before.empty else None


def _row(df, names):
    """First matching row of a statement DataFrame, or None."""
    if df is None or df.empty:
        return None
    for n in names:
        if n in df.index:
            return df.loc[n]
    return None


def _cell(series, col):
    if series is None:
        return None
    try:
        return num(series.get(col))
    except Exception:
        return None


REV = ["Total Revenue", "Operating Revenue"]
NI = ["Net Income Common Stockholders", "Net Income", "Net Income From Continuing Operation Net Minority Interest"]
OCF = ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]
CAPEX = ["Capital Expenditure"]
SBC = ["Stock Based Compensation"]
SHARES = ["Ordinary Shares Number", "Share Issued"]


def split_adjusted_shares(sh: float, later_splits: list[float], shares_now: float | None) -> float:
    """Bring a historical share count to today's share basis.

    A filing restates share counts only for splits that happened before it was
    filed, so a count may already include some of the later splits (NVDA's FY2021
    count includes the 2021 4:1 but not the 2024 10:1). Candidates are the count
    times each suffix of the later splits (oldest first); pick the one closest to
    today's count, since share counts rarely move by a split-sized ratio otherwise.
    """
    cands = [sh * math.prod(later_splits[i:]) for i in range(len(later_splits) + 1)]
    if not shares_now:
        return cands[0]
    return min(cands, key=lambda c: abs(math.log(c / shares_now)))


def get_fx(src: str | None, dst: str | None) -> pd.Series | None:
    """Daily rate to convert statements (src) into the trading currency (dst), e.g. TWD->USD."""
    if not src or not dst or src == dst:
        return None
    try:
        fx = yf.Ticker(f"{src}{dst}=X").history(period="max")["Close"]
        fx.index = fx.index.tz_localize(None)
        return fx if not fx.empty else None
    except Exception:
        return None


def fx_on(fx: pd.Series, d: pd.Timestamp) -> float:
    return close_on(fx, d) or float(fx.iloc[0])  # before the series starts: earliest rate


MONEY = ("revenue", "net_income", "ocf", "capex", "sbc")


def get_financials(t: yf.Ticker, close: pd.Series | None, market_cap: float | None,
                   price: float | None = None, fx: pd.Series | None = None) -> dict:
    """Annual history (oldest first) + TTM of the inputs the two DCF models need.

    Money values are in the trading currency (statements converted at each fiscal
    year end's FX rate when they differ, e.g. TSM reports in TWD). Market cap per
    fiscal year = split-adjusted close at FY end x share count on today's basis.
    """
    shares_now = market_cap / price if market_cap and price else None
    out = {"years": [], "ttm": None}
    try:
        inc, cf, bs = t.income_stmt, t.cashflow, t.balance_sheet
    except Exception:
        return out
    rev, ni = _row(inc, REV), _row(inc, NI)
    ocf, capex, sbc = _row(cf, OCF), _row(cf, CAPEX), _row(cf, SBC)
    shares = _row(bs, SHARES)

    try:
        splits = t.splits
        splits.index = splits.index.tz_localize(None)
    except Exception:
        splits = pd.Series(dtype=float)

    cols = set()
    for df in (inc, cf):
        if df is not None and not df.empty:
            cols |= set(df.columns)
    fields = ("revenue", "net_income", "ocf", "capex", "sbc")
    years = []
    for d in sorted(cols):
        y = {
            "label": sec.fiscal_label(pd.Timestamp(d).date()),
            "date": pd.Timestamp(d).strftime("%Y-%m-%d"),
            "revenue": _cell(rev, d), "net_income": _cell(ni, d),
            "ocf": _cell(ocf, d), "capex": _cell(capex, d), "sbc": _cell(sbc, d),
            "shares": _cell(shares, d), "source": "Yahoo",
        }
        if all(y[k] is None for k in ("revenue", "net_income", "ocf")):
            continue  # Yahoo pads with an empty oldest column
        years.append(y)

    # Longer history from SEC 10-K filings: fills gaps in Yahoo's years and adds older ones
    try:
        sec_rows = sec.annual_history(t.ticker)
    except Exception:
        sec_rows = []
    for s in sec_rows:
        s_end = pd.Timestamp(s["end"])
        match = next((y for y in years if abs((pd.Timestamp(y["date"]) - s_end).days) <= 20), None)
        if match:
            filled = False
            for k in fields + ("shares",):
                if match[k] is None and s[k] is not None:
                    match[k], filled = s[k], True
            if filled:
                match["source"] = "Yahoo+SEC"
        else:
            years.append({"label": s["label"], "date": s["end"], **{k: s[k] for k in fields},
                          "shares": s["shares"], "source": "SEC"})
    years.sort(key=lambda y: y["date"])

    if fx is not None:  # statements in another currency -> trading currency at that year's rate
        for y in years:
            rate = fx_on(fx, pd.Timestamp(y["date"]))
            for k in MONEY:
                if y[k] is not None:
                    y[k] *= rate

    for y in years:
        if y["shares"]:
            d = pd.Timestamp(y["date"])
            later = [float(r) for r in splits[splits.index > d].sort_index().tolist()] if len(splits) else []
            y["shares"] = split_adjusted_shares(y["shares"], later, shares_now)

    # ADRs: statements count ordinary shares, the price is per ADR (TSM: 1 ADR = 5 shares).
    # Rescale every year by the gap between today's ADR-equivalent count and the latest filing.
    latest = next((y for y in reversed(years) if y["shares"]), None)
    if shares_now and latest:
        ratio = shares_now / latest["shares"]
        if not 0.5 < ratio < 2:
            out["share_basis_ratio"] = ratio
            for y in years:
                if y["shares"]:
                    y["shares"] *= ratio

    for y in years:
        px = close_on(close, pd.Timestamp(y["date"])) if y["shares"] else None
        y["market_cap"] = px * y["shares"] if px else None
    out["years"] = years

    try:
        ti, tc = t.ttm_income_stmt, t.ttm_cashflow
        col_i = ti.columns[0] if ti is not None and not ti.empty else None
        col_c = tc.columns[0] if tc is not None and not tc.empty else None
        ttm = {
            "label": "TTM",
            "date": pd.Timestamp(col_i or col_c).strftime("%Y-%m-%d") if (col_i or col_c) is not None else None,
            "revenue": _cell(_row(ti, REV), col_i), "net_income": _cell(_row(ti, NI), col_i),
            "ocf": _cell(_row(tc, OCF), col_c), "capex": _cell(_row(tc, CAPEX), col_c),
            "sbc": _cell(_row(tc, SBC), col_c),
            "market_cap": market_cap,
        }
        if any(ttm[k] is not None for k in ("revenue", "net_income", "ocf")):
            if fx is not None:
                rate = float(fx.iloc[-1])
                for k in MONEY:
                    if ttm[k] is not None:
                        ttm[k] *= rate
            out["ttm"] = ttm
    except Exception:
        pass
    return out


def get_revenue_estimates(t: yf.Ticker, fx_rate: float = 1.0) -> list[dict]:
    """Analyst consensus revenue for the current (0y) and next (+1y) fiscal year.

    yearAgo lets the frontend tell which fiscal year each estimate belongs to.
    Converted to the trading currency when estimates are in another one.
    """
    rows = []
    try:
        df = t.revenue_estimate
        if df is None or df.empty:
            return rows
        for key, label in (("0y", "Current year"), ("+1y", "Next year")):
            if key not in df.index:
                continue
            r = df.loc[key]
            ccy_rate = fx_rate if str(r.get("currency", "")) not in ("", "USD") else 1.0
            money = lambda v: None if num(v) is None else num(v) * ccy_rate
            rows.append({
                "period": key, "label": label,
                "avg": money(r.get("avg")), "low": money(r.get("low")), "high": money(r.get("high")),
                "year_ago": money(r.get("yearAgoRevenue")),
                "analysts": num(r.get("numberOfAnalysts")),
                "growth": pct(r.get("growth")),
            })
    except Exception:
        pass
    return rows


def get_latest_quarter_end(t: yf.Ticker) -> str | None:
    """End date of the most recent reported quarter (tells whether a new fiscal year has begun)."""
    try:
        q = t.quarterly_income_stmt
        if q is not None and not q.empty:
            cols = [c for c in q.columns if q[c].notna().any()]
            if cols:
                return max(pd.Timestamp(c) for c in cols).strftime("%Y-%m-%d")
    except Exception:
        pass
    return None


_tnx: dict = {"at": 0.0, "value": None}


def get_treasury_10y() -> float | None:
    """US 10-year Treasury yield in percent (Yahoo ^TNX), cached 1 hour."""
    if time.time() - _tnx["at"] < 3600 and _tnx["value"] is not None:
        return _tnx["value"]
    try:
        close = yf.Ticker("^TNX").history(period="5d")["Close"].dropna()
        if not close.empty:
            _tnx.update(at=time.time(), value=round(float(close.iloc[-1]), 3))
    except Exception:
        pass
    return _tnx["value"]


def get_revenue_growth(t: yf.Ticker, years: list[dict]) -> dict:
    out = {"current_year": None, "next_year": None, "hist_cagr": None}
    try:
        df = t.revenue_estimate
        if df is not None and not df.empty and "growth" in df.columns:
            if "0y" in df.index:
                out["current_year"] = pct(df.loc["0y", "growth"])
            if "+1y" in df.index:
                out["next_year"] = pct(df.loc["+1y", "growth"])
    except Exception:
        pass
    pts = [(pd.Timestamp(y["date"]), y["revenue"]) for y in years if y.get("revenue")]
    if len(pts) >= 2:
        (d0, r0), (d1, r1) = pts[0], pts[-1]
        yrs = (d1 - d0).days / 365.25
        if r0 > 0 and r1 > 0 and yrs > 0:
            out["hist_cagr"] = round(((r1 / r0) ** (1 / yrs) - 1) * 100, 2)
    return out


def get_historical_pe(close: pd.Series | None, annual_eps) -> list[dict]:
    """P/E at each fiscal year end = closing price that day / that year's EPS."""
    if not annual_eps or close is None:
        return []
    rows = []
    for d, eps in annual_eps:
        price = close_on(close, d)
        if price is None:
            continue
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

    growth = get_growth_estimates(t)
    close = get_close(t)
    market_cap = num(info.get("marketCap"))
    fin_ccy, px_ccy = info.get("financialCurrency"), info.get("currency")
    fx = get_fx(fin_ccy, px_ccy)
    fin = get_financials(t, close, market_cap, price, fx)
    fx_now = float(fx.iloc[-1]) if fx is not None else 1.0
    # Annual EPS: Yahoo's reported EPS where it has it; for other years (older SEC years,
    # or tickers like NVDA with no EPS row) net income / split-adjusted shares.
    # Foreign filers/ADRs: Yahoo's EPS is per ordinary share in the home currency, so derive all of it.
    foreign = fx is not None or "share_basis_ratio" in fin
    annual = [] if foreign else get_annual_eps(t)
    for y in fin["years"]:
        d = pd.Timestamp(y["date"])
        if y.get("net_income") is not None and y.get("shares") and \
                not any(abs((d - a).days) <= 20 for a, _ in annual):
            annual.append((d, y["net_income"] / y["shares"]))
    annual.sort(key=lambda p: p[0])
    hist_pe = get_historical_pe(close, annual)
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
        "market_cap": market_cap,
        # Yahoo reports cash/debt in the statements' currency
        "cash": (num(info.get("totalCash")) or 0) * fx_now if info.get("totalCash") is not None else None,
        "debt": (num(info.get("totalDebt")) or 0) * fx_now if info.get("totalDebt") is not None else None,
        "statement_currency": fin_ccy,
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
        "financials": fin,
        "revenue_growth": get_revenue_growth(t, fin["years"]),
        "revenue_estimates": get_revenue_estimates(t, fx_now),
        "latest_quarter_end": get_latest_quarter_end(t),
        "treasury_10y": get_treasury_10y(),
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

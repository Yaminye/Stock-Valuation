"""SEC EDGAR companyfacts: long annual history (10-K) for US filers.

Free official API. SEC fair-access rules require a User-Agent with a contact
email and at most 10 requests/second. Without SEC_CONTACT_EMAIL this module
does nothing and the app falls back to Yahoo's ~4 years.
"""

import json
import os
import threading
import time
import urllib.request
from datetime import date, timedelta

SEC_EMAIL = os.getenv("SEC_CONTACT_EMAIL", "").strip()
USER_AGENT = f"StockValuation/1.0 {SEC_EMAIL}"
TTL = 86400  # filings change at most quarterly; cache a day

_lock = threading.Lock()
_last_call = [0.0]
_tickers: dict = {"at": 0.0, "map": {}}
_facts: dict[str, tuple[float, list[dict]]] = {}

# Companies switch tag names over time; earlier names in each list win when both exist.
CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"],
    "net_income": ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"],
    "ocf": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "sbc": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
}


def enabled() -> bool:
    return bool(SEC_EMAIL)


def _get(url: str):
    with _lock:  # stay well under 10 req/s
        wait = 0.15 - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def cik_for(ticker: str) -> int | None:
    if time.time() - _tickers["at"] > TTL or not _tickers["map"]:
        raw = _get("https://www.sec.gov/files/company_tickers.json")
        _tickers["map"] = {v["ticker"].upper(): int(v["cik_str"]) for v in raw.values()}
        _tickers["at"] = time.time()
    t = ticker.upper()
    return _tickers["map"].get(t) or _tickers["map"].get(t.replace(".", "-"))


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _annual(group: dict, names: list[str], unit: str = "USD", duration: bool = True) -> dict[date, float]:
    """{fiscal year end: value} from 10-K facts. Flow items must span ~1 year.
    Prefers earlier tag names, then the most recently filed value (restatements)."""
    best: dict[date, tuple[int, str, float]] = {}
    for prio, name in enumerate(names):
        for f in group.get(name, {}).get("units", {}).get(unit, []):
            if f.get("form") not in ("10-K", "10-K/A") or "end" not in f:
                continue
            end = _d(f["end"])
            if duration:
                if "start" not in f or not 350 <= (end - _d(f["start"])).days <= 380:
                    continue
            cur = best.get(end)
            if cur is None or prio < cur[0] or (prio == cur[0] and f.get("filed", "") > cur[1]):
                best[end] = (prio, f.get("filed", ""), float(f["val"]))
    return {k: v[2] for k, v in best.items()}


def fiscal_label(end: date) -> str:
    # Year of the period end, shifted so 52/53-week years ending Jan 1-3 count as the prior year
    return f"FY{(end - timedelta(days=20)).year}"


def annual_history(ticker: str) -> list[dict]:
    """Oldest-first annual rows: end, label, revenue, net_income, ocf, capex (negative), sbc, shares."""
    if not enabled():
        return []
    cik = cik_for(ticker)
    if cik is None:
        return []
    key = str(cik)
    hit = _facts.get(key)
    if hit and time.time() - hit[0] < TTL:
        return hit[1]

    facts = _get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").get("facts", {})
    gaap = facts.get("us-gaap", {})
    series = {k: _annual(gaap, names) for k, names in CONCEPTS.items()}
    shares_bs = _annual(gaap, ["CommonStockSharesOutstanding"], unit="shares", duration=False)
    shares_avg = _annual(gaap, ["WeightedAverageNumberOfDilutedSharesOutstanding"], unit="shares")
    del facts, gaap  # big JSON; free it before building rows

    ends = sorted(set(series["revenue"]) | set(series["net_income"]) | set(series["ocf"]))
    rows = []
    for end in ends:
        capex = series["capex"].get(end)
        sh_bs, sh_avg = shares_bs.get(end), shares_avg.get(end)
        if sh_bs and sh_avg and not 0.2 < sh_bs / sh_avg < 5:
            sh_bs = max(sh_bs, sh_avg)  # one of them mis-scaled (filed "in thousands"): too small, not too big
        rows.append({
            "end": end.isoformat(),
            "label": fiscal_label(end),
            "revenue": series["revenue"].get(end),
            "net_income": series["net_income"].get(end),
            "ocf": series["ocf"].get(end),
            "capex": -abs(capex) if capex is not None else None,  # SEC reports payments as positive
            "sbc": series["sbc"].get(end),
            "shares": sh_bs or sh_avg,
        })
    # Some filings report share counts in thousands (NVDA FY2008-09). A count ~1000x below
    # the company's typical count is that error, not a real change.
    counts = sorted(r["shares"] for r in rows if r["shares"])
    if counts:
        typical = counts[len(counts) // 2]
        for r in rows:
            if r["shares"] and r["shares"] * 200 < typical:
                r["shares"] *= 1000
    _facts[key] = (time.time(), rows)
    return rows

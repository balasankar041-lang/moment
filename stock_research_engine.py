"""
stock_research_engine.py

Full research layer for every current Plan 2 Top-50 stock.

This layer DOES NOT change:
- Plan 2 ranking
- BUY/HOLD/SELL signal
- Capital allocation

Configured for Groq free/on-demand tier (openai/gpt-oss-20b, 8,000 TPM):
- Uses reasoning_effort="low" and include_reasoning=False so reasoning tokens
  do not exhaust completion budget.
- Omits brittle server-side json_object validation and parses JSON cleanly in Python.
- Converts Yahoo Finance decimal ratios (ROE, margins, YoY growth) into explicit
  percentage strings ("24.0%"), Debt/Equity into ratio strings ("0.22x"), and
  Market Cap / Quarterly Revenue / Net Income into explicit INR Crore strings
  ("₹10,500 Cr") so the LLM never misreads units as 0.24% or Billions/Trillions.
- Collapses newlines and joins accidental lists in string fields so CSV stays clean.
- Paces requests and respects HTTP 429 Retry-After headers for 8,000 TPM safety.

Outputs:
    stock_research_ai.csv
    stock_research_sources.csv
"""

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

TOP50 = Path("live_plan2_top50.csv")
INTEL = Path("advanced_market_intelligence.csv")
SECTORS = Path("sector_wise_top50.csv")

OUT = Path("stock_research_ai.csv")
SOURCES_OUT = Path("stock_research_sources.csv")

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b").strip() or "openai/gpt-oss-20b"

# Free tier for openai/gpt-oss-20b is 8,000 TPM.
# Compact prompt + concise JSON output uses ~1,000-1,200 tokens/request.
# Pacing at ~10s per stock keeps throughput comfortably under 8,000 TPM.
REQUEST_PACE_SECONDS = float(os.getenv("GROQ_PACE_SECONDS", "10.0"))

STRING_FIELDS = [
    "executive_summary",
    "plan2_interpretation",
    "fundamental_picture",
    "quarterly_picture",
    "price_move_explanation",
    "volume_liquidity",
    "sector_impact",
    "global_impact",
    "government_policy_impact",
    "rbi_impact",
    "sebi_impact",
    "evidence_confidence",
]

LIST_FIELDS = [
    "positive_factors",
    "negative_factors",
    "consider",
    "do_not_assume",
    "watch_next",
    "risk_flags",
]


def s(v):
    if v is None:
        return ""
    try:
        if pd.isna(v):
            return ""
    except Exception:
        pass
    return str(v).strip()


def clean_single_line(v):
    """Normalize text to a clean single-line string without embedded newlines or raw list repr."""
    if isinstance(v, list):
        parts = [clean_single_line(x) for x in v]
        text = "; ".join(p for p in parts if p)
    elif isinstance(v, dict):
        parts = [f"{k}: {clean_single_line(val)}" for k, val in v.items() if clean_single_line(val)]
        text = "; ".join(parts)
    else:
        text = s(v)
    return re.sub(r"\s+", " ", text).strip()


def num(v, digits=2):
    try:
        val = float(v)
        if pd.isna(val):
            return None
        return round(val, digits)
    except Exception:
        return None


def fmt_cr(val_inr, digits=1):
    n = num(val_inr, 6)
    if n is None:
        return None
    cr = n / 1e7
    if digits == 0:
        return f"₹{round(cr):,} Cr"
    return f"₹{cr:,.{digits}f} Cr"


def fmt_pct_from_decimal(val, signed=False):
    n = num(val, 6)
    if n is None:
        return None
    pct = n * 100.0
    return f"{pct:+.1f}%" if signed else f"{pct:.1f}%"


def safe_json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)


def load_csv(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def get_symbol(row):
    for c in ("Stock", "Symbol", "Ticker"):
        if c in row and s(row[c]):
            return s(row[c])
    return ""


def get_plan2_data():
    top = load_csv(TOP50)
    if top.empty:
        raise RuntimeError("live_plan2_top50.csv is missing or empty.")

    top["Stock"] = top.apply(get_symbol, axis=1)

    intel = load_csv(INTEL)
    if not intel.empty:
        intel["Stock"] = intel.apply(get_symbol, axis=1)
        cols = [
            "Stock", "Momentum %", "Momentum Quality", "AI View",
            "Evidence Confidence", "Risk Flags", "1D Return %",
            "5D Return %", "20D Return %", "Volume vs 20D Avg",
            "Catalyst Assessment", "Why Selected", "Market Proxy",
            "Market 20D %",
        ]
        cols = [c for c in cols if c in intel.columns]
        if len(cols) > 1:
            top = top.merge(
                intel[cols].drop_duplicates("Stock"),
                on="Stock", how="left", suffixes=("", "_intel"),
            )

    sec = load_csv(SECTORS)
    if not sec.empty:
        sec["Stock"] = sec.apply(get_symbol, axis=1)
        if "Sector" in sec.columns:
            top = top.merge(
                sec[["Stock", "Sector"]].drop_duplicates("Stock"),
                on="Stock", how="left", suffixes=("", "_sector"),
            )
            if "Sector_sector" in top.columns:
                if "Sector" not in top.columns:
                    top["Sector"] = top["Sector_sector"]
                else:
                    top["Sector"] = top["Sector"].fillna(top["Sector_sector"])
                top.drop(columns=["Sector_sector"], inplace=True)

    # Avoid Pandas4Warning when filling mixed float64/object columns
    return top.astype(object).fillna("")


def price_and_volume(symbol):
    try:
        df = yf.download(
            symbol + ".NS",
            period="1y",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        if df.empty:
            return {"status": "unavailable"}

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        df = df.dropna(subset=["Close"])
        close = df["Close"].astype(float)
        volume = df["Volume"].astype(float) if "Volume" in df else pd.Series(index=df.index, dtype=float)

        def ret(days):
            if len(close) <= days:
                return None
            return f"{(float(close.iloc[-1]) / float(close.iloc[-days - 1]) - 1.0) * 100.0:+.1f}%"

        avg20 = volume.tail(20).mean() if len(volume) else None
        lastvol = volume.iloc[-1] if len(volume) else None
        vr = round(float(lastvol) / float(avg20), 2) if avg20 and avg20 > 0 else None

        out = {
            "status": "ok",
            "price_inr": f"₹{float(close.iloc[-1]):,.2f}",
            "ret_1d": ret(1),
            "ret_5d": ret(5),
            "ret_20d": ret(20),
            "ret_3m": ret(63),
            "ret_1y": ret(252),
            "high_52w": f"₹{float(close.tail(252).max()):,.2f}",
            "low_52w": f"₹{float(close.tail(252).min()):,.2f}",
            "vol_vs_20d_avg": f"{vr:.2f}x" if vr is not None else None,
            "_vol_ratio_num": vr,
        }
        return {k: v for k, v in out.items() if v is not None}
    except Exception:
        return {"status": "error"}


def fundamentals(symbol):
    """
    Collect fundamentals from Yahoo Finance and convert to explicit human units:
    - Market Cap: INR Crores ("₹10,500 Cr")
    - ROE, Profit Margin, Operating Margin, Revenue/Earnings Growth: decimal -> % ("24.0%")
    - Debt/Equity: Yahoo returns percentage (e.g. 21.8 -> "0.22x (21.8%)")
    - Dividend Yield: prefer trailingAnnualDividendYield (always decimal -> %)
    Returns (display_dict, raw_numeric_dict_for_risk_flags).
    """
    out = {"status": "unavailable"}
    raw_nums = {}
    try:
        t = yf.Ticker(symbol + ".NS")
        info = t.info or {}

        mcap = num(info.get("marketCap"), 0)
        if mcap is not None and mcap > 0:
            out["market_cap"] = fmt_cr(mcap, digits=0)

        pe = num(info.get("trailingPE"), 1)
        if pe is not None:
            out["trailing_pe"] = pe
            raw_nums["pe"] = pe

        fpe = num(info.get("forwardPE"), 1)
        if fpe is not None:
            out["forward_pe"] = fpe

        pb = num(info.get("priceToBook"), 2)
        if pb is not None:
            out["pb"] = pb

        # Yahoo returns these ratios as decimals (0.24 = 24.0%)
        roe = num(info.get("returnOnEquity"), 4)
        if roe is not None:
            out["roe"] = fmt_pct_from_decimal(roe)
            raw_nums["roe_pct"] = round(roe * 100.0, 2)

        pm = num(info.get("profitMargins"), 4)
        if pm is not None:
            out["profit_margin"] = fmt_pct_from_decimal(pm)

        om = num(info.get("operatingMargins"), 4)
        if om is not None:
            out["operating_margin"] = fmt_pct_from_decimal(om)

        rg = num(info.get("revenueGrowth"), 4)
        if rg is not None:
            out["revenue_growth_yoy"] = fmt_pct_from_decimal(rg, signed=True)
            raw_nums["rev_g_pct"] = round(rg * 100.0, 2)

        eg = num(info.get("earningsGrowth"), 4)
        if eg is not None:
            out["earnings_growth_yoy"] = fmt_pct_from_decimal(eg, signed=True)
            raw_nums["earn_g_pct"] = round(eg * 100.0, 2)

        # Yahoo returns debtToEquity in percent (e.g. 21.8 = 0.22x debt-to-equity)
        dte = num(info.get("debtToEquity"), 2)
        if dte is not None:
            dte_x = round(dte / 100.0, 2)
            out["debt_to_equity"] = f"{dte_x:.2f}x ({dte:.1f}%)"
            raw_nums["de_pct"] = dte

        # Dividend yield: trailingAnnualDividendYield is reliably decimal (0.0394 = 3.94%);
        # fallback to dividendYield which newer yfinance returns in % directly (e.g. 3.94).
        tdy = num(info.get("trailingAnnualDividendYield"), 5)
        if tdy is not None and tdy >= 0:
            out["dividend_yield"] = f"{tdy * 100.0:.2f}%"
        else:
            dy = num(info.get("dividendYield"), 4)
            if dy is not None and dy >= 0:
                dy_pct = dy if dy >= 0.25 else (dy * 100.0 if dy > 0 and dy < 0.05 else dy)
                out["dividend_yield"] = f"{dy_pct:.2f}%"

        if info.get("industry"):
            out["industry"] = clean_single_line(info.get("industry"))

        if len(out) > 1:
            out["status"] = "ok"
    except Exception:
        pass
    return out, raw_nums


def quarterly_data(symbol):
    result = {"status": "unavailable", "quarters": []}
    try:
        t = yf.Ticker(symbol + ".NS")
        q = t.quarterly_income_stmt
        if q is None or q.empty:
            return result
        q = q.iloc[:, :2]  # Latest 2 quarters to keep token count small
        rows = []
        for col in q.columns:
            item = {"period_end": str(col)[:10]}
            if "Total Revenue" in q.index and pd.notna(q.loc["Total Revenue", col]):
                item["revenue"] = fmt_cr(q.loc["Total Revenue", col], digits=1)
            if "Net Income" in q.index and pd.notna(q.loc["Net Income", col]):
                item["net_income"] = fmt_cr(q.loc["Net Income", col], digits=1)
            if "Diluted EPS" in q.index and pd.notna(q.loc["Diluted EPS", col]):
                item["eps_inr"] = f"₹{float(q.loc['Diluted EPS', col]):.2f}"
            rows.append(item)
        result["status"] = "ok"
        result["quarters"] = rows
    except Exception:
        pass
    return result


def recent_news(symbol):
    result = []
    try:
        t = yf.Ticker(symbol + ".NS")
        news = t.news or []
        for item in news[:6]:
            content = item.get("content", item)
            title = content.get("title", "")
            publisher = content.get("provider", {}).get("displayName", "")
            url = (
                content.get("canonicalUrl", {}).get("url")
                or content.get("clickThroughUrl", {}).get("url")
                or ""
            )
            pub = content.get("pubDate", "")
            if title:
                result.append({
                    "title": clean_single_line(title),
                    "publisher": clean_single_line(publisher),
                    "date": s(pub),
                    "url": s(url),
                })
    except Exception:
        pass
    return result


def risk_flags(price, raw_fund, quarterly):
    flags = []
    vr = price.get("_vol_ratio_num")
    if vr is not None and vr >= 3.0:
        flags.append("Unusual volume")
    dte = raw_fund.get("de_pct")
    if dte is not None and dte > 150.0:
        flags.append("High debt/equity (>1.5x)")
    pe = raw_fund.get("pe")
    if pe is not None and pe > 60.0:
        flags.append("High trailing P/E (>60)")
    rg = raw_fund.get("rev_g_pct")
    if rg is not None and rg < 0.0:
        flags.append("Negative revenue growth")
    eg = raw_fund.get("earn_g_pct")
    if eg is not None and eg < 0.0:
        flags.append("Negative earnings growth")
    if quarterly.get("status") != "ok":
        flags.append("Quarterly data unavailable")
    if price.get("status") != "ok":
        flags.append("Price data unavailable")
    return flags


def collect_stock(row):
    symbol = s(row["Stock"])
    price = price_and_volume(symbol)
    fund, raw_fund = fundamentals(symbol)
    qtr = quarterly_data(symbol)
    news_full = recent_news(symbol)

    flags = risk_flags(price, raw_fund, qtr)

    # Remove internal helper key before sending to LLM
    price_clean = {k: v for k, v in price.items() if not k.startswith("_")}

    # Compact prompt payload to stay well under Groq's 8,000 TPM free-tier limit
    plan2_compact = {}
    for k, short in (
        ("ID Rank", "id_rank"),
        ("Momentum Rank", "mom_rank"),
        ("Momentum %", "mom_12_2_pct"),
        ("1M Return %", "ret_1m_pct"),
        ("Current Trend", "trend"),
        ("ID", "id"),
        ("Portfolio Signal", "signal"),
        ("Sector", "sector"),
        ("Momentum Quality", "mom_quality"),
        ("Risk Flags", "plan2_risks"),
        ("Market 20D %", "market_20d_pct"),
    ):
        if k in row.index and s(row[k]):
            plan2_compact[short] = s(row[k])

    compact_news = [
        f"{n['title'][:110]} ({n['date'][:10]})"
        for n in news_full[:3]
    ]

    evidence = {
        "stock": symbol,
        "plan2": plan2_compact,
        "price": price_clean,
        "fundamentals": fund,
        "quarterly": qtr,
        "news": compact_news,
        "computed_flags": flags,
    }
    return evidence, news_full


def extract_json_object(text):
    """Extract a JSON object from raw model output (handles code fences or stray text)."""
    text = s(text)
    if not text:
        raise ValueError("Empty response content from model")

    # Direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Strip markdown code fences if present
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    # Fallback: locate outermost {...}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        obj = json.loads(cleaned[start:end + 1])
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not parse JSON from model output: {text[:180]}")


def normalize_report(symbol, parsed, fallback_flags):
    out = {"Stock": symbol}
    for f in STRING_FIELDS:
        val = parsed.get(f, "")
        cleaned = clean_single_line(val)
        out[f] = cleaned if cleaned else ("Low" if f == "evidence_confidence" else "No clear evidence available.")
    for f in LIST_FIELDS:
        val = parsed.get(f, [])
        if isinstance(val, str):
            val = [val] if val.strip() else []
        elif not isinstance(val, list):
            val = []
        out[f] = [clean_single_line(x) for x in val if clean_single_line(x)]
    if not out["risk_flags"] and fallback_flags:
        out["risk_flags"] = fallback_flags
    return out


def fallback_report(symbol, reason="AI research unavailable for this run.", flags=None):
    return {
        "Stock": symbol,
        "executive_summary": reason,
        "plan2_interpretation": "Use the Plan 2 fields supplied on the dashboard.",
        "fundamental_picture": "No AI conclusion.",
        "quarterly_picture": "No AI conclusion.",
        "price_move_explanation": "No clear evidence available.",
        "volume_liquidity": "No AI conclusion.",
        "sector_impact": "Not established.",
        "global_impact": "Not established.",
        "government_policy_impact": "Not established.",
        "rbi_impact": "Not established.",
        "sebi_impact": "Not established.",
        "positive_factors": [],
        "negative_factors": [],
        "consider": ["Retry after the AI/data service is available."],
        "do_not_assume": ["Do not infer a catalyst from price movement alone."],
        "watch_next": ["Next quarterly result", "New company filings", "Material sector/policy changes"],
        "risk_flags": flags if flags else ["AI unavailable"],
        "evidence_confidence": "Low",
    }


def groq_research(api_key, evidence):
    system_prompt = (
        "You are an evidence-first Indian equity analyst. Use ONLY the supplied JSON. "
        "Never invent facts, target prices, or causes. "
        "CRITICAL UNIT RULES: Keep ALL monetary values in Indian Rupees Crores ('₹... Cr') exactly as given — "
        "NEVER convert Crores into Billions (B) or Trillions (T). "
        "Keep ALL percentages (ROE, margins, growth, dividend yield) and Debt/Equity ratios ('0.22x') exactly as given — "
        "note that ROE >= 15% is strong, profit margin >= 10% is healthy, and Debt/Equity <= 0.5x is low debt. "
        "If data is missing, write 'No clear evidence available.' "
        "For global_impact, government_policy_impact, rbi_impact, sebi_impact write 'Not established.' "
        "unless directly supported by supplied news. "
        "Keep every string field a single plain sentence (<=25 words, no line breaks, never return arrays for string fields) "
        "and each array <=3 short items. "
        "Reply with ONLY a raw JSON object (no markdown, no explanation) having keys: "
        "executive_summary, plan2_interpretation, fundamental_picture, quarterly_picture, "
        "price_move_explanation, volume_liquidity, sector_impact, global_impact, "
        "government_policy_impact, rbi_impact, sebi_impact, evidence_confidence (High/Medium/Low), "
        "positive_factors, negative_factors, consider, do_not_assume, watch_next, risk_flags."
    )

    payload = {
        "model": GROQ_MODEL,
        "temperature": 0.1,
        "reasoning_effort": "low",
        "include_reasoning": False,
        "max_completion_tokens": 1800,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "Evidence JSON: " + safe_json(evidence)},
        ],
    }

    last_err = None
    for attempt in range(4):
        try:
            r = requests.post(
                GROQ_URL,
                headers={
                    "Authorization": "Bearer " + api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=90,
            )

            if r.status_code == 429 or r.status_code >= 500:
                retry_hdr = r.headers.get("retry-after") or r.headers.get("Retry-After")
                if retry_hdr:
                    try:
                        wait = min(65.0, float(retry_hdr) + 1.5)
                    except Exception:
                        wait = min(60.0, 12.0 * (attempt + 1))
                else:
                    m = re.search(r"try again in ([0-9.]+)s", r.text, flags=re.IGNORECASE)
                    wait = min(65.0, float(m.group(1)) + 2.0) if m else min(60.0, 12.0 * (attempt + 1))
                print(f"  Groq HTTP {r.status_code}; waiting {wait:.1f}s before retry {attempt + 1}/4...")
                time.sleep(wait)
                last_err = f"HTTP {r.status_code}: {r.text[:220]}"
                continue

            if not r.ok:
                last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                print(f"  Groq rejected request: {last_err}")
                break

            data = r.json()
            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            parsed = extract_json_object(content)
            return normalize_report(evidence["stock"], parsed, evidence.get("computed_flags", []))
        except Exception as exc:
            last_err = str(exc)
            print(f"  Attempt {attempt + 1}/4 parse/request error: {last_err[:180]}")
            time.sleep(4 * (attempt + 1))

    raise RuntimeError(last_err or "Groq request failed")


def main():
    top = get_plan2_data()
    api_key = os.getenv("GROQ_API_KEY", "").strip()

    results = []
    source_rows = []

    if not api_key:
        print("WARNING: GROQ_API_KEY is not set. Writing fallback research CSV without crashing pipeline.")
        for _, row in top.iterrows():
            symbol = s(row["Stock"])
            results.append(fallback_report(symbol, "GROQ_API_KEY secret is not configured."))
        pd.DataFrame(results).to_csv(OUT, index=False)
        pd.DataFrame(source_rows, columns=["Stock", "Source Type", "Publisher", "Date", "Title", "URL"]).to_csv(SOURCES_OUT, index=False)
        return

    print(f"Using Groq model: {GROQ_MODEL} | Pace: {REQUEST_PACE_SECONDS}s/stock")
    ok_count = 0

    for i, (_, row) in enumerate(top.iterrows(), start=1):
        symbol = s(row["Stock"])
        t0 = time.time()
        print(f"[{i}/{len(top)}] Collecting {symbol}")
        evidence, news_full = collect_stock(row)

        for n in news_full:
            source_rows.append({
                "Stock": symbol,
                "Source Type": "News discovery",
                "Publisher": n.get("publisher", ""),
                "Date": n.get("date", ""),
                "Title": n.get("title", ""),
                "URL": n.get("url", ""),
            })

        try:
            report = groq_research(api_key, evidence)
            results.append(report)
            ok_count += 1
            print(f"  AI research complete: {symbol} (success {ok_count}/{i})")
        except Exception as exc:
            results.append(fallback_report(symbol, flags=evidence.get("computed_flags", []) or ["AI unavailable"]))
            print(f"  AI research failed for {symbol}: {exc}")

        elapsed = time.time() - t0
        sleep_needed = max(0.0, REQUEST_PACE_SECONDS - elapsed)
        if i < len(top) and sleep_needed > 0:
            time.sleep(sleep_needed)

    pd.DataFrame(results).to_csv(OUT, index=False)
    pd.DataFrame(
        source_rows,
        columns=["Stock", "Source Type", "Publisher", "Date", "Title", "URL"],
    ).to_csv(SOURCES_OUT, index=False)

    print(f"Wrote {OUT} ({ok_count}/{len(results)} AI reports succeeded)")
    print(f"Wrote {SOURCES_OUT} ({len(source_rows)} source rows)")


if __name__ == "__main__":
    main()

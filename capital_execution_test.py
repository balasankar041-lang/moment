"""
Plan 2 Practical Capital Allocation — Concentrated Option 3 (Minimum Optimal Stock Count)

Rules (aligned with auto_allocation.js and index.html):
- Universe: Current Plan 2 Top 50 (live_plan2_top50.csv)
- Priority: High Momentum Rank within Plan 2 Top 50 (tie-break: Plan 2 ID Rank)
- Trend Safety: Skip WEAK trend stocks (Current Trend == "WEAK", or 1M/20D return <= -10%)
- Target Stock Count (minimum optimal ladder):
    < ₹5,000   -> 2 stocks (max 2/sector)
    < ₹10,000  -> 3 stocks (max 2/sector)
    < ₹15,000  -> 4 stocks (max 2/sector)
    < ₹50,000  -> 5 stocks (max 2/sector)  [₹20,000 default: 5 stocks, ₹4,000 base cap]
    < ₹1,00,000-> 6 stocks (max 2/sector)
    >= ₹1,00,000-> 8 stocks (max 3/sector)
- Equal Base Cap: Capital / Target Stocks (₹20,000 -> ₹4,000 per stock)
- Leftover Cash Top-Up (Pass 2): Deploy remaining cash into selected stocks in priority
  order (+1 share per round) up to 1.25x equal target (₹5,000 max per stock for ₹20,000)
- Whole shares only; total investment never exceeds CAPITAL
- Plan 2 ranking (live_plan2_top50.csv) is NOT modified
"""

from pathlib import Path
import math
import pandas as pd

CAPITAL = 20000.0
TOPUP_MULTIPLIER = 1.25

TOP50_FILE = Path("live_plan2_top50.csv")
SECTOR_FILE = Path("sector_wise_top50.csv")
INTEL_FILE = Path("advanced_market_intelligence.csv")
OUTPUT_FILE = Path("capital_auto_allocation.csv")
SUMMARY_FILE = Path("capital_execution_test.csv")


def allocation_rules(capital):
    capital = float(capital)
    if capital <= 0:
        return 0, 0.0, 0
    if capital < 5000:
        target_stocks, max_per_sector = 2, 2
    elif capital < 10000:
        target_stocks, max_per_sector = 3, 2
    elif capital < 15000:
        target_stocks, max_per_sector = 4, 2
    elif capital < 50000:
        target_stocks, max_per_sector = 5, 2
    elif capital < 100000:
        target_stocks, max_per_sector = 6, 2
    else:
        target_stocks, max_per_sector = 8, 3

    # Equal base cap per stock (e.g., ₹20,000 / 5 = ₹4,000)
    base_cap = round(capital / target_stocks, 2)
    return target_stocks, base_cap, max_per_sector


TARGET_STOCKS, BASE_CAP_PER_STOCK, MAX_PER_SECTOR = allocation_rules(CAPITAL)


def pick(row, names):
    for name in names:
        if name in row.index:
            value = row[name]
            if pd.notna(value) and str(value).strip() != "":
                return value
    return ""


def to_num(value):
    try:
        return float(str(value).replace("₹", "").replace(",", "").replace("%", "").strip())
    except Exception:
        return float("nan")


def momentum_pct(row):
    if "Momentum 12-2" in row.index and pd.notna(row["Momentum 12-2"]):
        raw = str(row["Momentum 12-2"]).strip()
        val = to_num(raw)
        if not math.isnan(val):
            return round(val if "%" in raw else val * 100.0, 2)
    raw = pick(row, ["Momentum %", "Momentum Return %", "Momentum", "Momentum Return"])
    if raw == "":
        return 0.0
    val = to_num(raw)
    return round(val, 2) if not math.isnan(val) else 0.0


def load_sector_map():
    if not SECTOR_FILE.exists():
        return {}
    try:
        sec = pd.read_csv(SECTOR_FILE)
        out = {}
        for _, r in sec.iterrows():
            sym = str(pick(r, ["Stock", "Symbol", "Ticker"])).strip().upper()
            sector = str(pick(r, ["Sector"])).strip()
            if sym and sector:
                out[sym] = sector
        return out
    except Exception:
        return {}


def load_intel_ret20_map():
    if not INTEL_FILE.exists():
        return {}
    try:
        intel = pd.read_csv(INTEL_FILE)
        out = {}
        for _, r in intel.iterrows():
            sym = str(pick(r, ["Stock", "Symbol", "Ticker"])).strip().upper()
            ret20 = to_num(pick(r, ["20D Return %", "1M Return %"]))
            if sym and not math.isnan(ret20):
                out[sym] = round(ret20, 2)
        return out
    except Exception:
        return {}


def resolve_trend_and_1m(row, stock_upper, intel_ret20):
    ret_1m = to_num(pick(row, ["1M Return %", "20D Return %"]))
    if math.isnan(ret_1m) and stock_upper in intel_ret20:
        ret_1m = intel_ret20[stock_upper]

    trend = str(pick(row, ["Current Trend", "Trend"]) or "").strip().upper()
    if not trend or trend == "N/A":
        if not math.isnan(ret_1m):
            if ret_1m > 0:
                trend = "UP"
            elif ret_1m <= -10.0:
                trend = "WEAK"
            else:
                trend = "PULLBACK"
        else:
            trend = "N/A"
    return trend, (round(ret_1m, 2) if not math.isnan(ret_1m) else float("nan"))


def main():
    if not TOP50_FILE.exists():
        raise FileNotFoundError(f"{TOP50_FILE} not found")

    df = pd.read_csv(TOP50_FILE)
    if df.empty:
        raise RuntimeError("live_plan2_top50.csv is empty")

    sector_map = load_sector_map()
    intel_ret20 = load_intel_ret20_map()

    candidates = []
    for idx, r in df.iterrows():
        stock = str(pick(r, ["Stock", "Symbol", "Ticker"])).strip()
        price = to_num(pick(r, ["Live Price", "Price", "Current Price"]))
        if not stock or math.isnan(price) or price <= 0:
            continue

        mom_rank_num = to_num(pick(r, ["Momentum Rank", "Momentum_Rank"]))
        id_rank_num = to_num(pick(r, ["ID Rank", "Rank", "Portfolio Rank"]))
        mom_rank = int(mom_rank_num) if not math.isnan(mom_rank_num) else (idx + 1)
        id_rank = int(id_rank_num) if not math.isnan(id_rank_num) else (idx + 1)

        sector = sector_map.get(stock.upper(), str(pick(r, ["Sector"]) or "Other").strip())
        trend, ret_1m = resolve_trend_and_1m(r, stock.upper(), intel_ret20)

        id_val = to_num(pick(r, ["ID", "Id", "ID Score"]))
        candidates.append({
            "Momentum Rank": mom_rank,
            "Rank": id_rank,
            "Stock": stock,
            "Sector": sector,
            "Live Price": round(price, 2),
            "Momentum %": momentum_pct(r),
            "1M Return %": ret_1m,
            "Trend": trend,
            "ID": round(id_val, 6) if not math.isnan(id_val) else 0.0,
            "Signal": pick(r, ["Portfolio Signal", "Signal"]),
        })

    # Concentrated Option 3: High Momentum priority within Plan 2 Top 50 (tie-break: Plan 2 ID Rank)
    candidates.sort(key=lambda x: (x["Momentum Rank"], x["Rank"], x["Stock"]))

    # Pass 1: Equal base-cap selection skipping WEAK trend stocks
    sector_count = {}
    selected = []
    skipped_weak = 0
    total_invested = 0.0

    for c in candidates:
        if len(selected) >= TARGET_STOCKS:
            break

        if c["Trend"] == "WEAK":
            skipped_weak += 1
            continue

        price = c["Live Price"]
        if price > BASE_CAP_PER_STOCK:
            continue

        sector = c["Sector"]
        if sector_count.get(sector, 0) >= MAX_PER_SECTOR:
            continue

        remaining = round(CAPITAL - total_invested, 2)
        if remaining < price:
            continue

        shares = math.floor(min(BASE_CAP_PER_STOCK, remaining) / price)
        if shares < 1:
            continue

        invested = round(shares * price, 2)
        if invested <= 0 or invested > BASE_CAP_PER_STOCK + 1e-9 or total_invested + invested > CAPITAL + 1e-9:
            continue

        total_invested = round(total_invested + invested, 2)
        sector_count[sector] = sector_count.get(sector, 0) + 1

        selected.append({
            "Rank": c["Rank"],
            "Momentum Rank": c["Momentum Rank"],
            "Stock": c["Stock"],
            "Sector": sector,
            "Trend": c["Trend"],
            "1M Return %": c["1M Return %"],
            "Live Price": price,
            "Momentum %": c["Momentum %"],
            "ID": c["ID"],
            "Signal": c["Signal"],
            "Target Amount": round(BASE_CAP_PER_STOCK, 2),
            "Shares": int(shares),
            "Invested Amount": invested,
        })

    # Pass 2: Leftover cash top-up (deploy idle cash into already-selected stocks in priority order)
    topup_cap = round((CAPITAL / max(1, len(selected))) * TOPUP_MULTIPLIER, 2) if selected else BASE_CAP_PER_STOCK
    if selected:
        changed = True
        while changed:
            changed = False
            for item in selected:
                remaining = round(CAPITAL - total_invested, 2)
                price = item["Live Price"]
                if remaining >= price - 1e-9 and (item["Invested Amount"] + price) <= topup_cap + 1e-9:
                    item["Shares"] += 1
                    item["Invested Amount"] = round(item["Invested Amount"] + price, 2)
                    total_invested = round(total_invested + price, 2)
                    changed = True

    out = pd.DataFrame(selected)
    cash = round(CAPITAL - total_invested, 2)

    if not out.empty:
        out["Weight %"] = (out["Invested Amount"] / CAPITAL * 100.0).round(2)
        out["Cash After Allocation"] = cash
    else:
        out = pd.DataFrame(columns=[
            "Rank", "Momentum Rank", "Stock", "Sector", "Trend", "1M Return %",
            "Live Price", "Momentum %", "ID", "Signal", "Target Amount",
            "Shares", "Invested Amount", "Weight %", "Cash After Allocation",
        ])

    # Safety checks
    if len(out) > TARGET_STOCKS:
        raise RuntimeError("More than TARGET_STOCKS stocks selected")
    if not out.empty:
        if (out["Invested Amount"] > topup_cap + 1e-9).any():
            raise RuntimeError("A stock exceeded TOPUP_CAP")
        if out["Invested Amount"].sum() > CAPITAL + 1e-9:
            raise RuntimeError("Allocation exceeded CAPITAL")

    out.to_csv(OUTPUT_FILE, index=False)

    summary = pd.DataFrame([{
        "Strategy": "Concentrated Option 3 (5-Stock Optimal): High Momentum + Skip WEAK + Equal Cap + Top-Up",
        "Capital": CAPITAL,
        "Base Cap Per Stock": BASE_CAP_PER_STOCK,
        "TopUp Cap Per Stock": topup_cap,
        "Max Per Sector": MAX_PER_SECTOR,
        "Target Stock Count": TARGET_STOCKS,
        "Executable Stock Count": len(out),
        "Skipped WEAK Stocks": skipped_weak,
        "Invested": total_invested,
        "Cash Remaining": cash,
        "Utilization %": round((total_invested / CAPITAL) * 100.0, 2) if CAPITAL > 0 else 0.0,
        "Status": "PASS" if len(out) >= min(TARGET_STOCKS, 3) else "LOW_COUNT",
    }])
    summary.to_csv(SUMMARY_FILE, index=False)

    print("Plan 2 Practical Allocation (Concentrated 5-Stock Option 3)")
    print(f"Capital: ₹{CAPITAL:,.2f}")
    print(f"Base cap/stock: ₹{BASE_CAP_PER_STOCK:,.2f} | Top-up cap/stock: ₹{topup_cap:,.2f}")
    print(f"Max per sector: {MAX_PER_SECTOR} | Skipped WEAK: {skipped_weak}")
    print(f"Target stocks: {TARGET_STOCKS} | Selected: {len(out)}")
    print(f"Invested: ₹{total_invested:,.2f} ({total_invested / CAPITAL * 100:.2f}%) | Cash: ₹{cash:,.2f}")
    print(f"Output: {OUTPUT_FILE}, {SUMMARY_FILE}")
    if not out.empty:
        print(out[["Momentum Rank", "Rank", "Stock", "Sector", "Trend", "1M Return %", "Live Price", "Shares", "Invested Amount", "Weight %"]].to_string(index=False))


if __name__ == "__main__":
    main()

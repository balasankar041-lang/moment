"""
swing_breakout_scanner.py  (v2 — Momentum Pullback Swing Scanner + Historical Backtest)

10-15 Day Momentum Pullback Swing Scanner & Backtest
(Separate tactical module — DOES NOT modify Plan 2 Top 50 ranking or 3-stock monthly allocation.)

Why v2 replaced the old 2-5 day breakout rules:
- The old +5.5% / -2.5% / 5-day breakout rules produced -90% (PF 0.60) on 2019-2026 Nifty 500
  data because -2.5% SL got stopped out by normal daily noise (61% SL hits) and chasing +3%..+7%
  green spikes ran straight into short-term profit booking.

v2 Pullback Swing Rules:
- Strong Structural Uptrend: Close > 50 DMA, 50 DMA > 200 DMA, 60D Return >= +8%, 120D Return >= +15%
- Institutional Liquidity Guard: Price >= ₹50 & <= ₹20,000, 20D median daily turnover >= ₹5 Cr
- Market Regime Filter: Nifty 500 Breadth (% of stocks above 50 DMA) >= 45% (avoids bear crashes)
- Healthy Pullback Entry (buy the dip, NOT the spike):
    - 5D Return in [-10%, 0%] OR 20D High Dist % in [-12%, -2.5%]
    - 1D Return in [-4.5%, +2.0%] (not crashing >4.5% today, not chasing >+2% spike)
    - Support Proximity: Close within +15% above 50 DMA (STRONG PULLBACK: within +10% & 5D in [-8%, -1%])
- Execution Plan (Clean 1:2 Risk-Reward):
    - Primary (15D Hold): GTT Target +10.5% (~₹1,012 net on ₹10k / ~₹2,020 net on ₹20k),
                          GTT Stop-Loss -5.0% (~₹538 max loss on ₹10k / ~₹1,076 on ₹20k),
                          Time Exit: Day 15
    - Fast Test (10D Hold): GTT Target +8.0%, GTT Stop-Loss -4.0%, Time Exit: Day 10

Outputs (exact same filenames so .github/workflows/run.yml needs ZERO changes):
    swing_breakout_signals.csv   (live daily pullback setups, up to Top 30)
    swing_backtest_summary.csv   (real historical backtest on cached daily Nifty 500 data)
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd

CAPITAL = 20000.0
DEFAULT_SLOT_10K = 10000.0

# Primary 15-day pullback parameters
TARGET_PCT = 0.105           # +10.5% GTT Target (~₹1,012 net on ₹10,000)
STOP_LOSS_PCT = 0.050        # -5.0% GTT Stop-Loss (~₹538 max loss on ₹10,000)
MAX_HOLD_DAYS = 15           # 15 trading days (~3 calendar weeks)

# Pullback & quality filters
MIN_PRICE = 50.0
MAX_PRICE = 20000.0
MIN_MEDIAN_TURNOVER_20D = 5e7  # ₹5 Cr median daily turnover (blocks illiquid/operator stocks)
MIN_RET_60D_PCT = 8.0
MIN_RET_120D_PCT = 15.0
MIN_1D_PCT = -4.5
MAX_1D_PCT = 2.0
MAX_ABOVE_50DMA_PCT = 15.0
STRONG_ABOVE_50DMA_PCT = 10.0
MIN_MARKET_BREADTH_PCT = 45.0  # Require >=45% of Nifty 500 above 50 DMA
SL_COOLDOWN_DAYS = 5           # Do not re-enter same stock for 5 trading days after SL

# Realistic NSE Delivery round-trip cost (excluding DP):
# 0.1% STT buy + 0.1% STT sell + 0.015% stamp + ~0.0075% NSE/SEBI/GST + ~0.10% slippage = ~0.32%
ROUND_TRIP_PCT_COST = 0.0032
DP_FEE_INR = 15.93             # CDSL/NSDL DP debit charge per stock sold (~₹13.5 + 18% GST)

CACHE_CLOSE = Path("data_cache/close.pkl")
CACHE_VOL = Path("data_cache/volume.pkl")
TOP50_FILE = Path("live_plan2_top50.csv")
RANKING_FILE = Path("live_plan2_ranking.csv")
SECTOR_FILE = Path("sector_wise_top50.csv")
INTEL_FILE = Path("advanced_market_intelligence.csv")

SIGNALS_OUT = Path("swing_breakout_signals.csv")
BACKTEST_OUT = Path("swing_backtest_summary.csv")


def to_num(val):
    try:
        v = float(str(val).replace("₹", "").replace(",", "").replace("%", "").replace("x", "").strip())
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def pick(row, names):
    for n in names:
        if n in row.index and pd.notna(row[n]) and str(row[n]).strip() != "":
            return row[n]
    return ""


def load_sector_and_universe():
    top50_set = set()
    emerging_set = set()
    sector_map = {}

    if TOP50_FILE.exists():
        try:
            df = pd.read_csv(TOP50_FILE)
            for _, r in df.iterrows():
                sym = str(pick(r, ["Stock", "Symbol", "Ticker"])).strip().upper()
                if sym:
                    top50_set.add(sym)
        except Exception:
            pass

    if SECTOR_FILE.exists():
        try:
            df = pd.read_csv(SECTOR_FILE)
            for _, r in df.iterrows():
                sym = str(pick(r, ["Stock", "Symbol", "Ticker"])).strip().upper()
                sec = str(pick(r, ["Sector"])).strip()
                if sym and sec:
                    sector_map[sym] = sec
        except Exception:
            pass

    if RANKING_FILE.exists():
        try:
            df = pd.read_csv(RANKING_FILE)
            for _, r in df.iterrows():
                sym = str(pick(r, ["Stock", "Symbol", "Ticker"])).strip().upper()
                sig = str(pick(r, ["Portfolio Signal", "Signal"])).strip().upper()
                trend = str(pick(r, ["Current Trend", "Trend"])).strip().upper()
                r1m = to_num(pick(r, ["1M Return %"]))
                r3m = to_num(pick(r, ["3M Return %"]))
                if sym and sig not in ("BUY", "HOLD") and trend == "UP" and np.isfinite(r1m) and r1m >= 8.0 and np.isfinite(r3m) and r3m >= 15.0:
                    emerging_set.add(sym)
        except Exception:
            pass

    return top50_set, emerging_set, sector_map


def estimate_trade_economics(price, capital_slot, target_pct=TARGET_PCT, sl_pct=STOP_LOSS_PCT):
    if not np.isfinite(price) or price <= 0 or price > capital_slot:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0

    shares = int(math.floor(capital_slot / price))
    if shares < 1:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0

    invested = round(shares * price, 2)
    target_px = round(price * (1.0 + target_pct), 2)
    sl_px = round(price * (1.0 - sl_pct), 2)

    est_fees = round(invested * ROUND_TRIP_PCT_COST + DP_FEE_INR, 2)
    est_net_profit = round(shares * (target_px - price) - est_fees, 2)
    est_max_loss = round(shares * (price - sl_px) + est_fees, 2)
    return shares, invested, target_px, sl_px, est_net_profit, est_max_loss


def compute_pullback_score(ret_60d, ret_5d, dist_50dma, dist_20h, universe_tag):
    uni_bonus = 15.0 if universe_tag == "Plan 2 Top 50" else (8.0 if universe_tag == "Emerging Radar" else 0.0)
    mom_pts = max(0.0, min(ret_60d, 60.0)) * 0.45
    # Reward clean controlled pullback (-2% to -8% from 20D high) and closeness to 50 DMA support
    dip_depth = min(abs(min(dist_20h, 0.0)), 10.0) * 1.4
    support_pts = max(0.0, (MAX_ABOVE_50DMA_PCT - max(dist_50dma, 0.0))) * 0.9
    cool_pts = min(abs(min(ret_5d, 0.0)), 8.0) * 1.0
    return round(float(uni_bonus + mom_pts + dip_depth + support_pts + cool_pts), 2)


def run_live_scanner_from_cache(close, volume, top50_set, emerging_set, sector_map):
    if close.shape[0] < 210:
        return pd.DataFrame(), np.nan

    last_close = close.iloc[-1]
    prev_close = close.iloc[-2]
    ret_1d = (last_close / prev_close - 1.0) * 100.0
    ret_5d = (last_close / close.iloc[-6] - 1.0) * 100.0
    ret_20d = (last_close / close.iloc[-21] - 1.0) * 100.0
    ret_60d = (last_close / close.iloc[-61] - 1.0) * 100.0
    ret_120d = (last_close / close.iloc[-121] - 1.0) * 100.0

    dma_50 = close.tail(50).mean()
    dma_200 = close.tail(200).mean()
    high_20 = close.tail(20).max()
    dist_20h = (last_close / high_20 - 1.0) * 100.0
    dist_50dma = (last_close / dma_50 - 1.0) * 100.0

    avg_vol_20 = volume.iloc[-21:-1].mean()
    last_vol = volume.iloc[-1]
    vol_ratio = last_vol / avg_vol_20.replace(0, np.nan)
    med_turnover_20 = (close.tail(20) * volume.tail(20)).median()

    # Market Breadth (% of valid Nifty 500 stocks above 50 DMA)
    valid_breadth = last_close.notna() & dma_50.notna() & (dma_50 > 0)
    breadth_pct = float(((last_close[valid_breadth] > dma_50[valid_breadth]).mean()) * 100.0) if valid_breadth.any() else 0.0
    regime = "RISK-ON" if breadth_pct >= MIN_MARKET_BREADTH_PCT else "CAUTION"

    as_of_date = str(close.index[-1].date())
    rows = []

    for sym in close.columns:
        px = float(last_close[sym]) if pd.notna(last_close[sym]) else np.nan
        r1 = float(ret_1d[sym]) if pd.notna(ret_1d[sym]) else np.nan
        r5 = float(ret_5d[sym]) if pd.notna(ret_5d[sym]) else np.nan
        r20 = float(ret_20d[sym]) if pd.notna(ret_20d[sym]) else np.nan
        r60 = float(ret_60d[sym]) if pd.notna(ret_60d[sym]) else np.nan
        r120 = float(ret_120d[sym]) if pd.notna(ret_120d[sym]) else np.nan
        d50 = float(dma_50[sym]) if pd.notna(dma_50[sym]) else np.nan
        d200 = float(dma_200[sym]) if pd.notna(dma_200[sym]) else np.nan
        d20h = float(dist_20h[sym]) if pd.notna(dist_20h[sym]) else np.nan
        d50_pct = float(dist_50dma[sym]) if pd.notna(dist_50dma[sym]) else np.nan
        vr = float(vol_ratio[sym]) if pd.notna(vol_ratio[sym]) else np.nan
        mt = float(med_turnover_20[sym]) if pd.notna(med_turnover_20[sym]) else 0.0

        if not all(np.isfinite([px, r1, r5, r20, r60, r120, d50, d200, d20h, d50_pct])):
            continue
        if px < MIN_PRICE or px > MAX_PRICE:
            continue
        if mt < MIN_MEDIAN_TURNOVER_20D:
            continue

        # 1. Strong Structural Uptrend
        if px <= d50 or d50 <= d200:
            continue
        if r60 < MIN_RET_60D_PCT or r120 < MIN_RET_120D_PCT:
            continue
        if d50_pct > MAX_ABOVE_50DMA_PCT:
            continue

        # 2. Controlled Pullback (not chasing spike, not crashing)
        if r1 < MIN_1D_PCT or r1 > MAX_1D_PCT:
            continue
        is_pullback = ((-10.0 <= r5 <= 0.0) or (-12.0 <= d20h <= -2.5))
        if not is_pullback:
            continue

        sym_u = str(sym).strip().upper()
        if sym_u in top50_set:
            uni = "Plan 2 Top 50"
        elif sym_u in emerging_set:
            uni = "Emerging Radar"
        else:
            uni = "Nifty 500"

        is_strong = (
            (-8.0 <= r5 <= -1.0) and
            (-10.0 <= d20h <= -2.5) and
            (d50_pct <= STRONG_ABOVE_50DMA_PCT)
        )
        grade = "STRONG PULLBACK" if is_strong else "WATCH PULLBACK"
        score = compute_pullback_score(r60, r5, d50_pct, d20h, uni)

        sh10, inv10, tgt_px, sl_px, net10, loss10 = estimate_trade_economics(px, DEFAULT_SLOT_10K)
        sh20, inv20, tgt_px20, sl_px20, net20, loss20 = estimate_trade_economics(px, CAPITAL)
        # Ensure Target/SL still populated if px > 10k but <= 20k
        if tgt_px == 0.0:
            tgt_px = tgt_px20
            sl_px = sl_px20

        rows.append({
            "Scan Date": as_of_date,
            "Market Regime": f"{regime} ({breadth_pct:.0f}% >50DMA)",
            "Setup Grade": grade,
            "Universe": uni,
            "Stock": sym_u,
            "Sector": sector_map.get(sym_u, "Other"),
            "Buy Price": round(px, 2),
            "50 DMA": round(d50, 2),
            "Above 50DMA %": round(d50_pct, 2),
            "1D Return %": round(r1, 2),
            "5D Return %": round(r5, 2),
            "60D Return %": round(r60, 2),
            "20D High Dist %": round(d20h, 2),
            "Vol vs 20D Avg": round(vr, 2) if np.isfinite(vr) else np.nan,
            "Pullback Score": score,
            "GTT Target (+10.5%)": tgt_px,
            "GTT Stop-Loss (-5.0%)": sl_px,
            "Shares (₹10k)": sh10,
            "Est Net Profit (₹10k)": net10,
            "Max Loss (₹10k)": loss10,
            "Shares (₹20k)": sh20,
            "Est Net Profit (₹20k)": net20,
            "Max Loss (₹20k)": loss20,
            "Max Hold": f"{MAX_HOLD_DAYS} Trading Days",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        grade_order = {"STRONG PULLBACK": 0, "WATCH PULLBACK": 1}
        out["_g"] = out["Setup Grade"].map(grade_order).fillna(9)
        out = (
            out.sort_values(["_g", "Pullback Score"], ascending=[True, False])
            .drop(columns=["_g"])
            .head(30)
            .reset_index(drop=True)
        )
    return out, breadth_pct


def run_live_scanner_fallback(top50_set, emerging_set, sector_map):
    """Fallback live pullback scanner using live_plan2_top50.csv + advanced_market_intelligence.csv."""
    if not (TOP50_FILE.exists() and INTEL_FILE.exists()):
        return pd.DataFrame()

    top50 = pd.read_csv(TOP50_FILE)
    intel = pd.read_csv(INTEL_FILE)
    merged = top50.merge(
        intel[["Stock", "1D Return %", "5D Return %", "20D Return %", "Volume vs 20D Avg", "20D High Distance %"]].drop_duplicates("Stock"),
        on="Stock",
        how="left",
    )

    rows = []
    for _, r in merged.iterrows():
        sym = str(pick(r, ["Stock", "Symbol"])).strip().upper()
        trend = str(pick(r, ["Current Trend"])).strip().upper()
        px = to_num(pick(r, ["Live Price", "Price"]))
        d50 = to_num(pick(r, ["50 DMA"]))
        r1 = to_num(pick(r, ["1D Return %"]))
        r5 = to_num(pick(r, ["5D Return %"]))
        r60 = to_num(pick(r, ["3M Return %", "20D Return %"]))
        vr = to_num(pick(r, ["Volume vs 20D Avg"]))
        d20h = to_num(pick(r, ["20D High Distance %"]))
        if not np.isfinite(d20h):
            d20h = 0.0

        if trend not in ("UP", "PULLBACK") or not all(np.isfinite([px, d50, r1, r5, r60])):
            continue
        if px < MIN_PRICE or px > MAX_PRICE or px <= d50:
            continue

        d50_pct = (px / d50 - 1.0) * 100.0
        if d50_pct > MAX_ABOVE_50DMA_PCT or r60 < MIN_RET_60D_PCT:
            continue
        if r1 < MIN_1D_PCT or r1 > MAX_1D_PCT:
            continue
        if not ((-10.0 <= r5 <= 0.0) or (-12.0 <= d20h <= -2.5)):
            continue

        uni = "Plan 2 Top 50"
        is_strong = (-8.0 <= r5 <= -1.0) and (-10.0 <= d20h <= -2.5) and (d50_pct <= STRONG_ABOVE_50DMA_PCT)
        grade = "STRONG PULLBACK" if is_strong else "WATCH PULLBACK"
        score = compute_pullback_score(r60, r5, d50_pct, d20h, uni)

        sh10, _, tgt_px, sl_px, net10, loss10 = estimate_trade_economics(px, DEFAULT_SLOT_10K)
        sh20, _, tgt_px20, sl_px20, net20, loss20 = estimate_trade_economics(px, CAPITAL)
        if tgt_px == 0.0:
            tgt_px, sl_px = tgt_px20, sl_px20

        rows.append({
            "Scan Date": "Latest CSV",
            "Market Regime": "CSV Mode",
            "Setup Grade": grade,
            "Universe": uni,
            "Stock": sym,
            "Sector": sector_map.get(sym, "Other"),
            "Buy Price": round(px, 2),
            "50 DMA": round(d50, 2),
            "Above 50DMA %": round(d50_pct, 2),
            "1D Return %": round(r1, 2),
            "5D Return %": round(r5, 2),
            "60D Return %": round(r60, 2),
            "20D High Dist %": round(d20h, 2),
            "Vol vs 20D Avg": round(vr, 2) if np.isfinite(vr) else np.nan,
            "Pullback Score": score,
            "GTT Target (+10.5%)": tgt_px,
            "GTT Stop-Loss (-5.0%)": sl_px,
            "Shares (₹10k)": sh10,
            "Est Net Profit (₹10k)": net10,
            "Max Loss (₹10k)": loss10,
            "Shares (₹20k)": sh20,
            "Est Net Profit (₹20k)": net20,
            "Max Loss (₹20k)": loss20,
            "Max Hold": f"{MAX_HOLD_DAYS} Trading Days",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        grade_order = {"STRONG PULLBACK": 0, "WATCH PULLBACK": 1}
        out["_g"] = out["Setup Grade"].map(grade_order).fillna(9)
        out = out.sort_values(["_g", "Pullback Score"], ascending=[True, False]).drop(columns=["_g"]).head(30).reset_index(drop=True)
    return out


def run_historical_backtest(close, volume):
    """
    Realistic close-to-close daily backtest of the Momentum Pullback Swing strategy
    across cached Nifty 500 daily data.

    Tests 3 configurations side-by-side (all after 0.32% round-trip cost + ₹15.93 DP fee):
      1) Pullback 1-Slot (₹20k | +10.5% / -5.0% | 15D)
      2) Pullback 2-Slot (₹10k | +10.5% / -5.0% | 15D)
      3) Pullback Fast 1-Slot (₹20k | +8.0% / -4.0% | 10D)
    """
    if close is None or volume is None or close.shape[0] < 240:
        return pd.DataFrame([{
            "Mode": "Pullback 1-Slot (₹20k | +10.5%/-5% | 15D)",
            "Period": "Unavailable (price cache missing)",
            "Total Trades": 0,
            "Win Rate %": 0.0,
            "Target Hits": 0,
            "SL Hits": 0,
            "Time Exits": 0,
            "Avg Win ₹": 0.0,
            "Avg Loss ₹": 0.0,
            "Net Avg / Trade ₹": 0.0,
            "Profit Factor": 0.0,
            "Total Net P&L ₹": 0.0,
            "Total Return %": 0.0,
            "Max Drawdown %": 0.0,
            "Avg Hold Days": 0.0,
            "Verdict": "NO CACHE",
        }])

    # Vectorized indicator matrices (strictly causal — no look-ahead bias)
    ret_1d = close.pct_change() * 100.0
    ret_5d = close.pct_change(5) * 100.0
    ret_60d = close.pct_change(60) * 100.0
    ret_120d = close.pct_change(120) * 100.0
    dma_50 = close.rolling(50).mean()
    dma_200 = close.rolling(200).mean()
    high_20 = close.rolling(20).max()
    dist_20h = (close / high_20 - 1.0) * 100.0
    dist_50dma = (close / dma_50 - 1.0) * 100.0
    med_turnover_20 = (close * volume).rolling(20).median()

    # Daily market breadth (% of active stocks above 50 DMA)
    valid_stocks = close.notna() & dma_50.notna() & (dma_50 > 0)
    above_50 = (close > dma_50) & valid_stocks
    breadth_series = (above_50.sum(axis=1) / valid_stocks.sum(axis=1).replace(0, np.nan)) * 100.0
    breadth_ok = (breadth_series >= MIN_MARKET_BREADTH_PCT).fillna(False).to_numpy(dtype=bool)

    # Strong Pullback entry mask
    signal_mask = (
        (close >= MIN_PRICE) &
        (close <= MAX_PRICE) &
        (med_turnover_20 >= MIN_MEDIAN_TURNOVER_20D) &
        (close > dma_50) &
        (dma_50 > dma_200) &
        (ret_60d >= MIN_RET_60D_PCT) &
        (ret_120d >= MIN_RET_120D_PCT) &
        (dist_50dma <= STRONG_ABOVE_50DMA_PCT) &
        (ret_1d >= MIN_1D_PCT) &
        (ret_1d <= MAX_1D_PCT) &
        (
            ((ret_5d >= -8.0) & (ret_5d <= -1.0)) |
            ((dist_20h >= -10.0) & (dist_20h <= -2.5))
        )
    )

    score_mat = (
        ret_60d.clip(lower=0.0, upper=60.0) * 0.45 +
        dist_20h.clip(upper=0.0).abs().clip(upper=10.0) * 1.4 +
        (MAX_ABOVE_50DMA_PCT - dist_50dma.clip(lower=0.0)).clip(lower=0.0) * 0.9 +
        ret_5d.clip(upper=0.0).abs().clip(upper=8.0) * 1.0
    )

    dates = close.index
    close_arr = close.to_numpy(dtype=float)
    sig_arr = signal_mask.fillna(False).to_numpy(dtype=bool)
    score_arr = score_mat.fillna(-1.0).to_numpy(dtype=float)
    n_days, _ = close_arr.shape

    start_idx = 205
    configs = [
        ("Pullback 1-Slot (₹20k | +10.5%/-5% | 15D)", 1, 0.105, 0.050, 15),
        ("Pullback 2-Slot (₹10k | +10.5%/-5% | 15D)", 2, 0.105, 0.050, 15),
        ("Pullback Fast 1-Slot (₹20k | +8%/-4% | 10D)", 1, 0.080, 0.040, 10),
    ]

    period_str = f"{dates[start_idx].date()} to {dates[n_days - 1].date()}"
    summary_rows = []

    for mode_label, max_slots, tgt_pct, sl_pct, hold_days in configs:
        end_idx = n_days - hold_days - 1
        equity = CAPITAL
        peak_equity = CAPITAL
        max_dd = 0.0
        open_positions = []
        cooldown_until = {}  # col -> day index until re-entry allowed
        trades = []

        for t in range(start_idx, end_idx):
            # 1. Evaluate exits on existing positions at day t close
            still_open = []
            for pos in open_positions:
                px_now = close_arr[t, pos["col"]]
                if not np.isfinite(px_now) or px_now <= 0:
                    still_open.append(pos)
                    continue

                days_held = t - pos["entry_idx"]
                gross_ret = (px_now / pos["entry_px"]) - 1.0
                reason = None
                if gross_ret >= tgt_pct:
                    reason = "TARGET"
                elif gross_ret <= -sl_pct:
                    reason = "STOP_LOSS"
                elif days_held >= hold_days:
                    reason = "TIME_EXIT"

                if reason is not None:
                    gross_pnl = pos["shares"] * (px_now - pos["entry_px"])
                    fees = pos["invested"] * ROUND_TRIP_PCT_COST + DP_FEE_INR
                    net_pnl = gross_pnl - fees
                    equity += net_pnl
                    trades.append({
                        "net_pnl": net_pnl,
                        "reason": reason,
                        "days": days_held,
                    })
                    if reason == "STOP_LOSS":
                        cooldown_until[pos["col"]] = t + SL_COOLDOWN_DAYS
                else:
                    still_open.append(pos)
            open_positions = still_open

            if equity > peak_equity:
                peak_equity = equity
            dd = (equity / peak_equity - 1.0) * 100.0 if peak_equity > 0 else 0.0
            if dd < max_dd:
                max_dd = dd

            # 2. Open new positions only when market breadth is healthy (RISK-ON)
            free_slots = max_slots - len(open_positions)
            if free_slots > 0 and breadth_ok[t] and equity > 2000.0:
                cand_cols = np.where(sig_arr[t])[0]
                if len(cand_cols) > 0:
                    held_cols = {p["col"] for p in open_positions}
                    cand_cols = [
                        c for c in cand_cols
                        if c not in held_cols and t >= cooldown_until.get(c, -1)
                    ]
                    cand_cols.sort(key=lambda c: score_arr[t, c], reverse=True)

                    slot_cap = min(CAPITAL, equity) / max_slots
                    for c in cand_cols:
                        if free_slots <= 0:
                            break
                        entry_px = close_arr[t, c]
                        if not np.isfinite(entry_px) or entry_px <= 0 or entry_px > slot_cap:
                            continue
                        shares = int(math.floor(slot_cap / entry_px))
                        if shares < 1:
                            continue
                        open_positions.append({
                            "col": c,
                            "entry_idx": t,
                            "entry_px": entry_px,
                            "shares": shares,
                            "invested": shares * entry_px,
                        })
                        free_slots -= 1

        total_trades = len(trades)
        if total_trades > 0:
            pnls = np.array([tr["net_pnl"] for tr in trades], dtype=float)
            wins = pnls[pnls > 0]
            losses = pnls[pnls <= 0]
            win_rate = round(float((pnls > 0).mean() * 100.0), 1)
            avg_win = round(float(wins.mean()), 2) if len(wins) else 0.0
            avg_loss = round(float(losses.mean()), 2) if len(losses) else 0.0
            net_avg = round(float(pnls.mean()), 2)
            gross_win = float(wins.sum()) if len(wins) else 0.0
            gross_loss = abs(float(losses.sum())) if len(losses) else 0.0
            pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
            total_net = round(float(pnls.sum()), 2)
            total_ret_pct = round((total_net / CAPITAL) * 100.0, 2)
            avg_hold = round(float(np.mean([tr["days"] for tr in trades])), 2)
            tgt_hits = sum(1 for tr in trades if tr["reason"] == "TARGET")
            sl_hits = sum(1 for tr in trades if tr["reason"] == "STOP_LOSS")
            time_exits = sum(1 for tr in trades if tr["reason"] == "TIME_EXIT")

            if total_trades >= 25 and pf >= 1.25 and net_avg > 0:
                verdict = "POSITIVE EDGE"
            elif total_trades >= 15 and pf >= 1.05 and net_avg > 0:
                verdict = "MARGINAL EDGE"
            else:
                verdict = "NO EDGE AFTER COSTS"
        else:
            win_rate = avg_win = avg_loss = net_avg = pf = total_net = total_ret_pct = avg_hold = 0.0
            tgt_hits = sl_hits = time_exits = 0
            verdict = "INSUFFICIENT TRADES"

        summary_rows.append({
            "Mode": mode_label,
            "Period": period_str,
            "Total Trades": total_trades,
            "Win Rate %": win_rate,
            "Target Hits": tgt_hits,
            "SL Hits": sl_hits,
            "Time Exits": time_exits,
            "Avg Win ₹": avg_win,
            "Avg Loss ₹": avg_loss,
            "Net Avg / Trade ₹": net_avg,
            "Profit Factor": pf,
            "Total Net P&L ₹": total_net,
            "Total Return %": total_ret_pct,
            "Max Drawdown %": round(max_dd, 2),
            "Avg Hold Days": avg_hold,
            "Verdict": verdict,
        })

    return pd.DataFrame(summary_rows)


def main():
    top50_set, emerging_set, sector_map = load_sector_and_universe()

    close = volume = None
    if CACHE_CLOSE.exists() and CACHE_VOL.exists():
        try:
            close = pd.read_pickle(CACHE_CLOSE)
            volume = pd.read_pickle(CACHE_VOL)
            close.index = pd.to_datetime(close.index)
            volume.index = pd.to_datetime(volume.index)
            close = close.sort_index()
            volume = volume.sort_index()
            print(f"Loaded daily cache: {close.shape[0]} days x {close.shape[1]} stocks (last: {close.index[-1].date()})")
        except Exception as exc:
            print(f"Cache load failed ({exc}); falling back to CSV mode.")
            close = volume = None

    if close is not None and volume is not None:
        signals_df, breadth = run_live_scanner_from_cache(close, volume, top50_set, emerging_set, sector_map)
        bt_df = run_historical_backtest(close, volume)
        print(f"Latest Nifty 500 Market Breadth (>50 DMA): {breadth:.1f}%")
    else:
        signals_df = run_live_scanner_fallback(top50_set, emerging_set, sector_map)
        bt_df = run_historical_backtest(None, None)

    if signals_df.empty:
        signals_df = pd.DataFrame(columns=[
            "Scan Date", "Market Regime", "Setup Grade", "Universe", "Stock", "Sector",
            "Buy Price", "50 DMA", "Above 50DMA %", "1D Return %", "5D Return %", "60D Return %",
            "20D High Dist %", "Vol vs 20D Avg", "Pullback Score",
            "GTT Target (+10.5%)", "GTT Stop-Loss (-5.0%)",
            "Shares (₹10k)", "Est Net Profit (₹10k)", "Max Loss (₹10k)",
            "Shares (₹20k)", "Est Net Profit (₹20k)", "Max Loss (₹20k)", "Max Hold",
        ])

    signals_df.to_csv(SIGNALS_OUT, index=False)
    bt_df.to_csv(BACKTEST_OUT, index=False)

    print(f"Wrote {SIGNALS_OUT} ({len(signals_df)} live pullback setups)")
    if not signals_df.empty:
        cols = [
            "Setup Grade", "Universe", "Stock", "Buy Price", "50 DMA",
            "5D Return %", "20D High Dist %", "GTT Target (+10.5%)", "GTT Stop-Loss (-5.0%)",
            "Shares (₹10k)", "Est Net Profit (₹10k)"
        ]
        print(signals_df[cols].to_string(index=False))

    print(f"\nWrote {BACKTEST_OUT}")
    print(bt_df.to_string(index=False))


if __name__ == "__main__":
    main()

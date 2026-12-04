"""
swing_breakout_scanner.py

2-5 Day Momentum Breakout Swing Scanner + Historical Backtest
(Separate tactical module — DOES NOT modify Plan 2 Top 50 ranking or 3-stock monthly allocation.)

Strategy Rules:
- Trend Filter: Close > 50 DMA and Close > 20 DMA (confirmed UP trend)
- Momentum & Proximity: 20D return > 0% and Close within 4% of 20D High
- Fresh Volume Breakout: Volume / 20D Avg Volume >= 1.5x (STRONG >= 2.0x, WATCH 1.5x-2.0x)
- No Overbought Chase: 1D Return between +1.5% and +7.0%
- Execution Plan (₹20,000 capital):
    - GTT Target: +5.5% (~₹1,000+ net on ₹20,000 after statutory & DP charges)
    - Strict GTT Stop-Loss: -2.5% (~₹500 max loss on ₹20,000)
    - Time Exit: Close on Day 5 if neither Target nor Stop-Loss triggers

Outputs:
    swing_breakout_signals.csv   (live daily setups)
    swing_backtest_summary.csv   (real historical backtest on cached daily Nifty 500 data)
"""

import math
from pathlib import Path
import numpy as np
import pandas as pd

CAPITAL = 20000.0
TARGET_PCT = 0.055          # +5.5% GTT Target
STOP_LOSS_PCT = 0.025       # -2.5% GTT Stop-Loss
MAX_HOLD_DAYS = 5           # 5 trading days time exit
MIN_1D_PCT = 1.5            # Min +1.5% fresh breakout day
MAX_1D_PCT = 7.0            # Skip >+7% overextended spikes
STRONG_VOL_RATIO = 2.0      # >= 2.0x = STRONG BREAKOUT
WATCH_VOL_RATIO = 1.5       # 1.5x to 2.0x = WATCH
MAX_DIST_20D_HIGH_PCT = -4.0 # Within 4% of 20D high

# Realistic NSE Delivery round-trip cost (excluding DP):
# 0.1% STT buy + 0.1% STT sell + 0.015% stamp + ~0.0075% NSE/SEBI/GST + ~0.10% slippage = ~0.32%
ROUND_TRIP_PCT_COST = 0.0032
DP_FEE_INR = 15.93          # CDSL/NSDL DP debit charge per stock sold (~₹13.5 + 18% GST)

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


def estimate_trade_economics(price, capital_slot):
    if not np.isfinite(price) or price <= 0 or price > capital_slot:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0

    shares = int(math.floor(capital_slot / price))
    if shares < 1:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0

    invested = round(shares * price, 2)
    target_px = round(price * (1.0 + TARGET_PCT), 2)
    sl_px = round(price * (1.0 - STOP_LOSS_PCT), 2)

    est_fees = round(invested * ROUND_TRIP_PCT_COST + DP_FEE_INR, 2)
    est_net_profit = round(shares * (target_px - price) - est_fees, 2)
    est_max_loss = round(shares * (price - sl_px) + est_fees, 2)
    return shares, invested, target_px, sl_px, est_net_profit, est_max_loss


def compute_breakout_score(ret_1d, ret_20d, vol_ratio, universe_tag):
    bonus = 10.0 if universe_tag == "Plan 2 Top 50" else (5.0 if universe_tag == "Emerging Radar" else 0.0)
    score = bonus + min(vol_ratio, 5.0) * 8.0 + ret_1d * 2.5 + max(0.0, min(ret_20d, 40.0)) * 0.4
    return round(float(score), 2)


def run_live_scanner_from_cache(close, volume, top50_set, emerging_set, sector_map):
    if close.shape[0] < 65:
        return pd.DataFrame()

    # Precompute latest metrics vectorized
    last_close = close.iloc[-1]
    prev_close = close.iloc[-2]
    ret_1d = (last_close / prev_close - 1.0) * 100.0
    ret_5d = (last_close / close.iloc[-6] - 1.0) * 100.0
    ret_20d = (last_close / close.iloc[-21] - 1.0) * 100.0

    dma_20 = close.tail(20).mean()
    dma_50 = close.tail(50).mean()
    high_20 = close.tail(20).max()
    dist_20h = (last_close / high_20 - 1.0) * 100.0

    avg_vol_20 = volume.iloc[-21:-1].mean()
    last_vol = volume.iloc[-1]
    vol_ratio = last_vol / avg_vol_20.replace(0, np.nan)

    as_of_date = str(close.index[-1].date())
    rows = []

    for sym in close.columns:
        px = float(last_close[sym]) if pd.notna(last_close[sym]) else np.nan
        r1 = float(ret_1d[sym]) if pd.notna(ret_1d[sym]) else np.nan
        r5 = float(ret_5d[sym]) if pd.notna(ret_5d[sym]) else np.nan
        r20 = float(ret_20d[sym]) if pd.notna(ret_20d[sym]) else np.nan
        d20 = float(dma_20[sym]) if pd.notna(dma_20[sym]) else np.nan
        d50 = float(dma_50[sym]) if pd.notna(dma_50[sym]) else np.nan
        d20h = float(dist_20h[sym]) if pd.notna(dist_20h[sym]) else np.nan
        vr = float(vol_ratio[sym]) if pd.notna(vol_ratio[sym]) else np.nan
        lv = float(last_vol[sym]) if pd.notna(last_vol[sym]) else 0.0

        if not all(np.isfinite([px, r1, r5, r20, d20, d50, d20h, vr])):
            continue
        if px <= 0 or px > CAPITAL:
            continue
        # Basic liquidity guard: >= ₹2 Cr turnover on breakout day
        if px * lv < 2e7:
            continue

        # Core Swing Breakout Filters
        if px <= d50 or px <= d20:
            continue
        if r20 <= 0.0:
            continue
        if r1 < MIN_1D_PCT or r1 > MAX_1D_PCT:
            continue
        if vr < WATCH_VOL_RATIO:
            continue
        if d20h < MAX_DIST_20D_HIGH_PCT:
            continue

        sym_u = str(sym).strip().upper()
        if sym_u in top50_set:
            uni = "Plan 2 Top 50"
        elif sym_u in emerging_set:
            uni = "Emerging Radar"
        else:
            uni = "Nifty 500"

        grade = "STRONG BREAKOUT" if vr >= STRONG_VOL_RATIO else "WATCH"
        score = compute_breakout_score(r1, r20, vr, uni)

        sh20, inv20, tgt_px, sl_px, net20, loss20 = estimate_trade_economics(px, CAPITAL)
        sh10, inv10, _, _, net10, loss10 = estimate_trade_economics(px, CAPITAL / 2.0)

        rows.append({
            "Scan Date": as_of_date,
            "Setup Grade": grade,
            "Universe": uni,
            "Stock": sym_u,
            "Sector": sector_map.get(sym_u, "Other"),
            "Buy Price": round(px, 2),
            "50 DMA": round(d50, 2),
            "1D Return %": round(r1, 2),
            "5D Return %": round(r5, 2),
            "20D Return %": round(r20, 2),
            "Vol vs 20D Avg": round(vr, 2),
            "20D High Dist %": round(d20h, 2),
            "Breakout Score": score,
            "GTT Target (+5.5%)": tgt_px,
            "GTT Stop-Loss (-2.5%)": sl_px,
            "Shares (₹20k)": sh20,
            "Invested (₹20k)": inv20,
            "Est Net Profit (₹20k)": net20,
            "Max Loss (₹20k)": loss20,
            "Shares (₹10k)": sh10,
            "Max Hold": f"{MAX_HOLD_DAYS} Trading Days",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        grade_order = {"STRONG BREAKOUT": 0, "WATCH": 1}
        out["_g"] = out["Setup Grade"].map(grade_order).fillna(9)
        out = out.sort_values(["_g", "Breakout Score"], ascending=[True, False]).drop(columns=["_g"]).head(15).reset_index(drop=True)
    return out


def run_live_scanner_fallback(top50_set, emerging_set, sector_map):
    """Fallback live scanner using live_plan2_top50.csv + advanced_market_intelligence.csv if cache is unavailable."""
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
        r20 = to_num(pick(r, ["20D Return %", "1M Return %"]))
        vr = to_num(pick(r, ["Volume vs 20D Avg"]))
        d20h = to_num(pick(r, ["20D High Distance %"]))
        if not np.isfinite(d20h):
            d20h = 0.0

        if trend != "UP" or not all(np.isfinite([px, r1, r20, vr])):
            continue
        if px <= 0 or px > CAPITAL:
            continue
        if np.isfinite(d50) and px <= d50:
            continue
        if r1 < MIN_1D_PCT or r1 > MAX_1D_PCT:
            continue
        if vr < WATCH_VOL_RATIO:
            continue
        if d20h < MAX_DIST_20D_HIGH_PCT:
            continue

        grade = "STRONG BREAKOUT" if vr >= STRONG_VOL_RATIO else "WATCH"
        uni = "Plan 2 Top 50"
        score = compute_breakout_score(r1, r20, vr, uni)
        sh20, inv20, tgt_px, sl_px, net20, loss20 = estimate_trade_economics(px, CAPITAL)
        sh10, _, _, _, _, _ = estimate_trade_economics(px, CAPITAL / 2.0)

        rows.append({
            "Scan Date": "Latest CSV",
            "Setup Grade": grade,
            "Universe": uni,
            "Stock": sym,
            "Sector": sector_map.get(sym, "Other"),
            "Buy Price": round(px, 2),
            "50 DMA": round(d50, 2) if np.isfinite(d50) else np.nan,
            "1D Return %": round(r1, 2),
            "5D Return %": round(r5, 2) if np.isfinite(r5) else np.nan,
            "20D Return %": round(r20, 2),
            "Vol vs 20D Avg": round(vr, 2),
            "20D High Dist %": round(d20h, 2),
            "Breakout Score": score,
            "GTT Target (+5.5%)": tgt_px,
            "GTT Stop-Loss (-2.5%)": sl_px,
            "Shares (₹20k)": sh20,
            "Invested (₹20k)": inv20,
            "Est Net Profit (₹20k)": net20,
            "Max Loss (₹20k)": loss20,
            "Shares (₹10k)": sh10,
            "Max Hold": f"{MAX_HOLD_DAYS} Trading Days",
        })

    out = pd.DataFrame(rows)
    if not out.empty:
        grade_order = {"STRONG BREAKOUT": 0, "WATCH": 1}
        out["_g"] = out["Setup Grade"].map(grade_order).fillna(9)
        out = out.sort_values(["_g", "Breakout Score"], ascending=[True, False]).drop(columns=["_g"]).reset_index(drop=True)
    return out


def run_historical_backtest(close, volume):
    """
    Realistic close-to-close daily backtest of the 2-5 Day Breakout Swing strategy
    across cached Nifty 500 daily data (STRONG BREAKOUT: Vol >= 2.0x, 1D in +1.5%..+7.0%,
    Close > 50 DMA & 20 DMA, 20D return > 0%, within 4% of 20D high, turnover >= ₹2 Cr).

    Simulates non-overlapping portfolio execution on ₹20,000 capital for:
      1) 1-Slot Focused (₹20,000 per trade, 1 stock at a time)
      2) 2-Slot Split   (₹10,000 per trade, up to 2 stocks concurrently)
    Deducts 0.32% round-trip STT/stamp/txn/slippage + ₹15.93 DP fee on every closed trade.
    """
    if close is None or volume is None or close.shape[0] < 120:
        return pd.DataFrame([{
            "Mode": "1-Slot (₹20,000/trade)",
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

    # Vectorized indicator matrices
    ret_1d = close.pct_change() * 100.0
    ret_20d = close.pct_change(20) * 100.0
    dma_20 = close.rolling(20).mean()
    dma_50 = close.rolling(50).mean()
    high_20 = close.rolling(20).max()
    dist_20h = (close / high_20 - 1.0) * 100.0
    avg_vol_20 = volume.shift(1).rolling(20).mean()
    vol_ratio = volume / avg_vol_20.replace(0, np.nan)
    turnover = close * volume

    signal_mask = (
        (close > dma_50) &
        (close > dma_20) &
        (ret_20d > 0.0) &
        (ret_1d >= MIN_1D_PCT) &
        (ret_1d <= MAX_1D_PCT) &
        (vol_ratio >= STRONG_VOL_RATIO) &
        (dist_20h >= MAX_DIST_20D_HIGH_PCT) &
        (turnover >= 2e7) &
        (close <= CAPITAL)
    )

    score_mat = vol_ratio.clip(upper=5.0) * 8.0 + ret_1d * 2.5 + ret_20d.clip(lower=0.0, upper=40.0) * 0.4

    dates = close.index
    close_arr = close.to_numpy(dtype=float)
    sig_arr = signal_mask.fillna(False).to_numpy(dtype=bool)
    score_arr = score_mat.fillna(-1.0).to_numpy(dtype=float)
    n_days, n_cols = close_arr.shape

    start_idx = 60
    end_idx = n_days - MAX_HOLD_DAYS - 1
    period_str = f"{dates[start_idx].date()} to {dates[n_days - 1].date()}"

    summary_rows = []
    for mode_label, max_slots in [("1-Slot (₹20,000/trade)", 1), ("2-Slot (₹10,000/trade)", 2)]:
        equity = CAPITAL
        peak_equity = CAPITAL
        max_dd = 0.0
        open_positions = []  # dicts: col, entry_idx, entry_px, shares, invested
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
                if gross_ret >= TARGET_PCT:
                    reason = "TARGET"
                elif gross_ret <= -STOP_LOSS_PCT:
                    reason = "STOP_LOSS"
                elif days_held >= MAX_HOLD_DAYS:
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
                else:
                    still_open.append(pos)
            open_positions = still_open

            # Update equity peak & drawdown
            if equity > peak_equity:
                peak_equity = equity
            dd = (equity / peak_equity - 1.0) * 100.0 if peak_equity > 0 else 0.0
            if dd < max_dd:
                max_dd = dd

            # 2. Open new positions if free slots exist
            free_slots = max_slots - len(open_positions)
            if free_slots > 0 and equity > 2000.0:
                cand_cols = np.where(sig_arr[t])[0]
                if len(cand_cols) > 0:
                    held_cols = {p["col"] for p in open_positions}
                    cand_cols = [c for c in cand_cols if c not in held_cols]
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

            if total_trades >= 30 and pf >= 1.25 and net_avg > 0:
                verdict = "POSITIVE EDGE"
            elif pf >= 1.05 and net_avg > 0:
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
        signals_df = run_live_scanner_from_cache(close, volume, top50_set, emerging_set, sector_map)
        bt_df = run_historical_backtest(close, volume)
    else:
        signals_df = run_live_scanner_fallback(top50_set, emerging_set, sector_map)
        bt_df = run_historical_backtest(None, None)

    if signals_df.empty:
        signals_df = pd.DataFrame(columns=[
            "Scan Date", "Setup Grade", "Universe", "Stock", "Sector", "Buy Price", "50 DMA",
            "1D Return %", "5D Return %", "20D Return %", "Vol vs 20D Avg", "20D High Dist %",
            "Breakout Score", "GTT Target (+5.5%)", "GTT Stop-Loss (-2.5%)",
            "Shares (₹20k)", "Invested (₹20k)", "Est Net Profit (₹20k)", "Max Loss (₹20k)",
            "Shares (₹10k)", "Max Hold",
        ])

    signals_df.to_csv(SIGNALS_OUT, index=False)
    bt_df.to_csv(BACKTEST_OUT, index=False)

    print(f"Wrote {SIGNALS_OUT} ({len(signals_df)} live setups)")
    if not signals_df.empty:
        print(signals_df[["Setup Grade", "Universe", "Stock", "Buy Price", "1D Return %", "Vol vs 20D Avg", "GTT Target (+5.5%)", "GTT Stop-Loss (-2.5%)", "Shares (₹20k)", "Est Net Profit (₹20k)"]].to_string(index=False))

    print(f"\nWrote {BACKTEST_OUT}")
    print(bt_df.to_string(index=False))


if __name__ == "__main__":
    main()

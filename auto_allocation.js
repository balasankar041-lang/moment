/*
Plan 2 Automatic Capital Allocation Engine — Concentrated 5-Stock Option 3
(High Momentum priority within Plan 2 Top 50 + Skip WEAK trend + Equal Cap + Leftover Cash Top-Up)
Single source of truth imported by index.html and aligned with capital_execution_test.py.
*/

function autoPick(row, names) {
    for (const name of names) {
        if (
            row[name] !== undefined &&
            row[name] !== null &&
            String(row[name]).trim() !== ""
        ) {
            return row[name];
        }
    }
    return "";
}

function autoNum(value) {
    if (value === "" || value === null || value === undefined) return NaN;
    const n = Number(
        String(value)
            .replace(/₹/g, "")
            .replace(/,/g, "")
            .replace(/%/g, "")
            .trim()
    );
    return Number.isFinite(n) ? n : NaN;
}

function getAllocationRules(capital) {
    capital = Number(capital);
    if (!Number.isFinite(capital) || capital <= 0) {
        return {
            targetStocks: 0,
            maxPerStock: 0,
            topupMultiplier: 1.25,
            maxPerSector: 3,
        };
    }

    let targetStocks;
    let maxPerSector;
    if (capital < 5000) {
        targetStocks = 2;
        maxPerSector = 2;
    } else if (capital < 10000) {
        targetStocks = 3;
        maxPerSector = 2;
    } else if (capital < 15000) {
        targetStocks = 4;
        maxPerSector = 2;
    } else if (capital < 50000) {
        targetStocks = 5;
        maxPerSector = 2;
    } else if (capital < 100000) {
        targetStocks = 6;
        maxPerSector = 2;
    } else {
        targetStocks = 8;
        maxPerSector = 3;
    }

    // Equal base cap per stock (e.g., ₹20,000 / 5 = ₹4,000)
    const maxPerStock = Number((capital / targetStocks).toFixed(2));

    return {
        targetStocks,
        maxPerStock,
        topupMultiplier: 1.25,
        maxPerSector,
    };
}

function resolveCandidateTrend(row) {
    const ret1m = autoNum(autoPick(row, ["1M Return %", "20D Return %"]));
    let trend = String(autoPick(row, ["Current Trend", "Trend"]) || "").trim().toUpperCase();
    if (!trend || trend === "N/A") {
        if (Number.isFinite(ret1m)) {
            if (ret1m > 0) trend = "UP";
            else if (ret1m <= -10) trend = "WEAK";
            else trend = "PULLBACK";
        } else {
            trend = "N/A";
        }
    }
    return {
        trend,
        ret1m: Number.isFinite(ret1m) ? Number(ret1m.toFixed(2)) : null,
    };
}

function calculateAutoAllocation(stocks, capital, options = {}) {
    capital = Number(capital);

    if (!Number.isFinite(capital) || capital <= 0) {
        return {
            rows: [],
            invested: 0,
            cash: capital || 0,
            stockCount: 0,
            maxPerStock: 0,
            topupCap: 0,
            targetStocks: 0,
            skippedWeak: 0,
            utilizationPct: 0,
        };
    }

    const sortBy = options.sortBy || "momentum"; // Option 3 default: High Momentum within Plan 2 Top 50
    const skipWeak = options.skipWeak !== undefined ? Boolean(options.skipWeak) : true;
    const enableTopUp = options.enableTopUp !== undefined ? Boolean(options.enableTopUp) : true;

    const { targetStocks, maxPerStock, topupMultiplier, maxPerSector } = getAllocationRules(capital);

    const candidates = stocks
        .map((row, index) => {
            const priceRaw = autoNum(autoPick(row, ["Live Price", "Price", "Current Price"]));
            const price = Number.isFinite(priceRaw) ? Number(priceRaw.toFixed(2)) : 0;

            const idRankRaw = autoNum(autoPick(row, ["ID Rank", "Rank", "Portfolio Rank"]));
            const momRankRaw = autoNum(autoPick(row, ["Momentum Rank", "Momentum_Rank"]));
            const rank = Number.isFinite(idRankRaw) ? Math.trunc(idRankRaw) : index + 1;
            const momentumRank = Number.isFinite(momRankRaw) ? Math.trunc(momRankRaw) : index + 1;

            const sector = String(autoPick(row, ["Sector"]) || "Other").trim();
            const stock = String(autoPick(row, ["Stock", "Symbol", "Ticker"]) || "").trim();
            const { trend, ret1m } = resolveCandidateTrend(row);

            return {
                original: row,
                stock,
                sector,
                price,
                rank,
                momentumRank,
                trend,
                ret1m,
            };
        })
        .filter((x) => x.stock && x.price > 0)
        .sort((a, b) => {
            if (sortBy === "plan2") {
                return (a.rank - b.rank) || (a.momentumRank - b.momentumRank) || a.stock.localeCompare(b.stock);
            }
            return (a.momentumRank - b.momentumRank) || (a.rank - b.rank) || a.stock.localeCompare(b.stock);
        });

    // Pass 1: Initial equal-cap selection skipping WEAK trend stocks
    const selected = [];
    const sectorCount = {};
    let invested = 0;
    let skippedWeak = 0;

    for (const candidate of candidates) {
        if (selected.length >= targetStocks) {
            break;
        }

        if (skipWeak && candidate.trend === "WEAK") {
            skippedWeak += 1;
            continue;
        }

        const { stock, sector, price, rank, momentumRank, trend, ret1m, original } = candidate;

        if (price > maxPerStock) {
            continue;
        }

        if ((sectorCount[sector] || 0) >= maxPerSector) {
            continue;
        }

        const remaining = Number((capital - invested).toFixed(2));
        if (remaining < price) {
            continue;
        }

        const allowed = Math.min(maxPerStock, remaining);
        const shares = Math.floor(allowed / price);
        if (shares < 1) {
            continue;
        }

        const amount = Number((shares * price).toFixed(2));
        if (amount <= 0 || amount > maxPerStock + 1e-9 || invested + amount > capital + 1e-9) {
            continue;
        }

        selected.push({
            rank,
            momentumRank,
            stock,
            sector,
            trend,
            ret1m,
            price,
            shares,
            invested: amount,
            weight: 0,
            momentum: autoPick(original, ["Momentum 12-2", "Momentum %", "Momentum", "Momentum Return"]),
            id: autoPick(original, ["ID", "Id", "ID Score"]),
            signal: autoPick(original, ["Portfolio Signal", "Signal"]),
        });

        invested = Number((invested + amount).toFixed(2));
        sectorCount[sector] = (sectorCount[sector] || 0) + 1;
    }

    // Pass 2: Leftover cash top-up (deploy idle cash into selected stocks in priority order)
    const topupCap = selected.length > 0
        ? Number(((capital / selected.length) * topupMultiplier).toFixed(2))
        : maxPerStock;

    if (enableTopUp && selected.length > 0) {
        let changed = true;
        while (changed) {
            changed = false;
            for (const item of selected) {
                const remaining = Number((capital - invested).toFixed(2));
                if (remaining >= item.price - 1e-9 && (item.invested + item.price) <= topupCap + 1e-9) {
                    item.shares += 1;
                    item.invested = Number((item.invested + item.price).toFixed(2));
                    invested = Number((invested + item.price).toFixed(2));
                    changed = true;
                }
            }
        }
    }

    selected.forEach((row) => {
        row.weight = Number(((row.invested / capital) * 100).toFixed(2));
    });

    const cash = Number((capital - invested).toFixed(2));
    const utilizationPct = capital > 0 ? Number(((invested / capital) * 100).toFixed(2)) : 0;

    return {
        rows: selected,
        invested: Number(invested.toFixed(2)),
        cash,
        stockCount: selected.length,
        maxPerStock: Number(maxPerStock.toFixed(2)),
        topupCap: Number(topupCap.toFixed(2)),
        targetStocks,
        skippedWeak,
        utilizationPct,
    };
}

if (typeof module !== "undefined" && module.exports) {
    module.exports = { calculateAutoAllocation, getAllocationRules };

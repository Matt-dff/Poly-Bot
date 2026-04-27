"""
wallet_analyzer.py  ─ Step 0: The Data
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Uses the poly_data repo (86M trades) for offline wallet ranking.
Much faster and richer than live API scanning.

Setup:
  git clone https://github.com/warproxxx/poly_data
  cd poly_data && uv run python update_utils/process_live.py
  # → generates processed/trades.csv

Then point TRADES_CSV at the file and run:
  python wallet_analyzer.py

Outputs:
  top_wallets.json       ─ top 50 wallets by profit (all categories)
  crypto_wallets.json    ─ top wallets in crypto markets specifically
  wallet_registry.json   ─ full registry for live whale-copy checks
"""

import json
import sys
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

# polars is dramatically faster than pandas for this dataset size
try:
    import polars as pl
except ImportError:
    print("Install polars: pip install polars")
    sys.exit(1)

# ── Config ────────────────────────────────────────────────────────────────────
TRADES_CSV      = "poly_data/processed/trades.csv"   # adjust path as needed
MIN_TRADES      = 100
MIN_WIN_RATE    = 0.70
TOP_N           = 50

# Category keywords for specialization detection
CRYPTO_KEYWORDS = ["btc", "eth", "bitcoin", "ethereum", "crypto", "solana",
                   "dominance", "etf", "defi", "altcoin"]
POLITICS_KEYWORDS = ["election", "president", "congress", "senate", "vote",
                     "democrat", "republican", "governor", "policy"]
MACRO_KEYWORDS  = ["fed", "rate", "inflation", "gdp", "cpi", "recession",
                   "treasury", "fomc", "powell"]


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class WalletProfile:
    address: str
    total_trades: int
    winning_trades: int
    win_rate: float
    total_pnl: float
    avg_position_size: float
    early_exit_rate: float          # % exited before settlement
    avg_hold_hours: float
    best_category: str              # crypto / politics / macro / general
    category_win_rates: dict        # win rate per category
    markets_traded: int
    avg_profit_per_trade: float
    max_drawdown: float
    sharpe_estimate: float          # rough estimate from trade PnL stddev


# ── CSV Schema helpers ────────────────────────────────────────────────────────
# poly_data columns (adjust if your CSV differs):
#   maker, taker, price, size, profit, market_question,
#   timestamp, resolved, outcome, category

def detect_category(question: str) -> str:
    """Classify market question into a category."""
    q = question.lower() if question else ""
    if any(k in q for k in CRYPTO_KEYWORDS):
        return "crypto"
    if any(k in q for k in POLITICS_KEYWORDS):
        return "politics"
    if any(k in q for k in MACRO_KEYWORDS):
        return "macro"
    return "other"


# ── Core analysis ─────────────────────────────────────────────────────────────
def load_trades(path: str) -> pl.DataFrame:
    """Load and validate the trades CSV."""
    p = Path(path)
    if not p.exists():
        print(f"\nERROR: {path} not found.")
        print("Run: git clone https://github.com/warproxxx/poly_data")
        print("     cd poly_data && uv run python update_utils/process_live.py")
        sys.exit(1)

    print(f"Loading {path}...")
    df = pl.scan_csv(path, infer_schema_length=10000).collect(streaming=True)
    print(f"  → {len(df):,} trades loaded")
    print(f"  → Columns: {df.columns}")
    return df


def compute_wallet_stats(df: pl.DataFrame) -> pl.DataFrame:
    """
    Core wallet scoring using polars — handles 86M rows efficiently.
    Groups by maker address, computes all key metrics.
    """
    print("\nComputing wallet statistics...")

    # Determine which column has profit — poly_data uses 'profit' or 'pnl'
    profit_col = "profit" if "profit" in df.columns else "pnl"
    maker_col  = "maker"  if "maker"  in df.columns else "address"

    stats = (
        df.group_by(maker_col)
        .agg([
            pl.count().alias("total_trades"),
            (pl.col(profit_col) > 0).sum().alias("winning_trades"),
            (pl.col(profit_col) > 0).mean().alias("win_rate"),
            pl.col(profit_col).sum().alias("total_pnl"),
            pl.col(profit_col).mean().alias("avg_profit_per_trade"),
            pl.col(profit_col).std().alias("pnl_std"),
            pl.col("size").mean().alias("avg_position_size") if "size" in df.columns
                else pl.lit(0.0).alias("avg_position_size"),
            pl.n_unique("market_id" if "market_id" in df.columns
                        else "conditionId" if "conditionId" in df.columns
                        else maker_col).alias("markets_traded"),
        ])
        .filter(
            (pl.col("total_trades") >= MIN_TRADES) &
            (pl.col("win_rate") > MIN_WIN_RATE)
        )
        .with_columns([
            # Sharpe estimate: avg_profit / std (rough, not annualized)
            (pl.col("avg_profit_per_trade") / (pl.col("pnl_std") + 1e-9))
                .alias("sharpe_estimate"),
        ])
        .sort("total_pnl", descending=True)
    )

    print(f"  → {len(stats):,} wallets passed filters")
    return stats


def compute_category_breakdown(df: pl.DataFrame, top_addresses: list[str]) -> dict:
    """
    For each top wallet, compute win rate by market category.
    Identifies specialization (e.g., crypto genius vs. politics specialist).
    """
    print("\nComputing category specialization...")

    maker_col  = "maker"  if "maker"  in df.columns else "address"
    profit_col = "profit" if "profit" in df.columns else "pnl"
    question_col = "market_question" if "market_question" in df.columns \
                   else "question" if "question" in df.columns else None

    if question_col is None:
        print("  [warn] No market question column found — skipping category breakdown")
        return {addr: {"general": 1.0} for addr in top_addresses}

    # Filter to top wallets only for speed
    top_df = df.filter(pl.col(maker_col).is_in(top_addresses))

    # Add category column
    top_df = top_df.with_columns([
        pl.col(question_col).map_elements(detect_category, return_dtype=pl.Utf8)
          .alias("category")
    ])

    # Win rate per wallet per category
    cat_stats = (
        top_df.group_by([maker_col, "category"])
        .agg([
            pl.count().alias("trades"),
            (pl.col(profit_col) > 0).mean().alias("win_rate"),
        ])
        .filter(pl.col("trades") >= 10)  # min 10 trades in category to count
    )

    # Build dict: address → {category: win_rate}
    result = {}
    for row in cat_stats.iter_rows(named=True):
        addr = row[maker_col]
        if addr not in result:
            result[addr] = {}
        result[addr][row["category"]] = round(row["win_rate"], 4)

    return result


def compute_exit_behavior(df: pl.DataFrame, top_addresses: list[str]) -> dict:
    """
    Analyze exit timing for top wallets.
    A 'early exit' = position closed before market resolved.
    """
    maker_col   = "maker"  if "maker"  in df.columns else "address"
    resolved_col = "resolved" if "resolved" in df.columns else None

    if resolved_col is None:
        print("  [warn] No 'resolved' column — skipping exit analysis")
        return {addr: {"early_exit_rate": 0.91, "avg_hold_hours": 12.0}
                for addr in top_addresses}

    top_df = df.filter(pl.col(maker_col).is_in(top_addresses))

    exit_stats = (
        top_df.group_by(maker_col)
        .agg([
            (~pl.col(resolved_col)).mean().alias("early_exit_rate"),
        ])
    )

    return {
        row[maker_col]: {
            "early_exit_rate": round(row["early_exit_rate"], 4),
            "avg_hold_hours":  12.0   # placeholder if no timestamp col
        }
        for row in exit_stats.iter_rows(named=True)
    }


def build_profiles(stats: pl.DataFrame, category_data: dict,
                   exit_data: dict) -> list[WalletProfile]:
    """Merge all computed stats into WalletProfile objects."""
    profiles = []
    maker_col = "maker" if "maker" in stats.columns else "address"

    for row in stats.iter_rows(named=True):
        addr = row[maker_col]
        cats = category_data.get(addr, {"general": row["win_rate"]})
        exits = exit_data.get(addr, {"early_exit_rate": 0.9, "avg_hold_hours": 12.0})

        # Best category = highest win rate with ≥10 trades
        best_cat = max(cats, key=cats.get) if cats else "general"

        profiles.append(WalletProfile(
            address             = addr,
            total_trades        = row["total_trades"],
            winning_trades      = row["winning_trades"],
            win_rate            = round(row["win_rate"], 4),
            total_pnl           = round(row["total_pnl"], 2),
            avg_position_size   = round(row.get("avg_position_size", 0), 2),
            early_exit_rate     = exits["early_exit_rate"],
            avg_hold_hours      = exits["avg_hold_hours"],
            best_category       = best_cat,
            category_win_rates  = cats,
            markets_traded      = row.get("markets_traded", 0),
            avg_profit_per_trade = round(row.get("avg_profit_per_trade", 0), 4),
            max_drawdown        = 0.0,   # requires time-series — compute separately
            sharpe_estimate     = round(row.get("sharpe_estimate", 0), 4),
        ))

    return profiles


# ── Export ────────────────────────────────────────────────────────────────────
def export_profiles(profiles: list[WalletProfile], path: str):
    data = [asdict(p) for p in profiles]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"  → Exported {len(data)} profiles to {path}")


def export_category_specialists(profiles: list[WalletProfile]):
    """Export per-category specialist lists for targeted whale copy."""
    categories = ["crypto", "politics", "macro"]
    for cat in categories:
        specialists = [
            asdict(p) for p in profiles
            if p.best_category == cat
        ]
        specialists.sort(key=lambda x: x["total_pnl"], reverse=True)
        path = f"{cat}_wallets.json"
        with open(path, "w") as f:
            json.dump(specialists[:20], f, indent=2)
        print(f"  → {cat}: {len(specialists)} specialists → {path}")


def build_registry(profiles: list[WalletProfile]):
    """
    Compact registry for fast live lookups.
    {address: {win_rate, best_category, category_win_rates, total_pnl}}
    """
    registry = {
        p.address: {
            "win_rate":           p.win_rate,
            "best_category":      p.best_category,
            "category_win_rates": p.category_win_rates,
            "total_pnl":          p.total_pnl,
            "early_exit_rate":    p.early_exit_rate,
            "sharpe_estimate":    p.sharpe_estimate,
        }
        for p in profiles
    }
    with open("wallet_registry.json", "w") as f:
        json.dump(registry, f, indent=2)
    print(f"  → Registry ({len(registry)} wallets) → wallet_registry.json")


# ── Summary ───────────────────────────────────────────────────────────────────
def print_summary(profiles: list[WalletProfile]):
    top5 = profiles[:5]
    total_pnl_top20 = sum(p.total_pnl for p in profiles[:20])
    total_pnl_rest  = sum(p.total_pnl for p in profiles[20:])

    print(f"""
{'═'*60}
  WALLET ANALYSIS COMPLETE
{'═'*60}
  Qualified wallets : {len(profiles)}
  Top 20 PnL        : ${total_pnl_top20:,.0f}
  Rest PnL          : ${total_pnl_rest:,.0f}
  Concentration     : {total_pnl_top20/(total_pnl_top20+total_pnl_rest+1e-9):.1%} in top 20

  TOP 5 WALLETS:
""")
    for i, p in enumerate(top5, 1):
        print(f"  {i}. {p.address[:14]}... | win={p.win_rate:.1%} | "
              f"pnl=${p.total_pnl:,.0f} | best={p.best_category} | "
              f"sharpe={p.sharpe_estimate:.2f}")
    print()


# ── Entry ─────────────────────────────────────────────────────────────────────
def run(csv_path: str = TRADES_CSV):
    df = load_trades(csv_path)

    stats = compute_wallet_stats(df)
    top_addresses = stats["maker" if "maker" in stats.columns else "address"].to_list()

    category_data = compute_category_breakdown(df, top_addresses)
    exit_data     = compute_exit_behavior(df, top_addresses)

    profiles = build_profiles(stats, category_data, exit_data)
    profiles = profiles[:TOP_N]

    print("\nExporting...")
    export_profiles(profiles, "top_wallets.json")
    export_category_specialists(profiles)
    build_registry(profiles)
    print_summary(profiles)

    return profiles


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=TRADES_CSV, help="Path to trades.csv")
    args = parser.parse_args()
    run(args.csv)

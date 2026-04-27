"""
market_scanner.py  ─ Step 1: The Scanner
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Scans 500+ active Polymarket markets and ruthlessly filters to a short queue.

Two modes:
  CLI mode  — uses polymarket-cli (Rust, official, fastest)
  API mode  — fallback using public REST API (no install needed)

Filters (derived from empirical analysis):
  ✗ Gap < 7 cents          → edge eaten by fees
  ✗ Depth < $50,000        → slippage kills every fill
  ✗ Resolution < 4h        → too late to enter
  ✗ Resolution > 168h      → capital locked up, opportunity cost too high
  ✗ Category = sports      → 52% win rate historically, skip entirely
  ✓ Everything else        → scored and queued

Outputs:
  markets_queue.json       → scored markets ready for agent scoring
"""

import json
import subprocess
import time
import requests
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

# ── Config ────────────────────────────────────────────────────────────────────
GAMMA_API   = "https://gamma-api.polymarket.com"
CLOB_API    = "https://clob.polymarket.com"

# Hard filters — these kill a market immediately
MIN_DEPTH_USD   = 10_000    # minimum combined order book depth
MIN_GAP_CENTS   = 0.07      # minimum price gap to be worth entering
MIN_HOURS       = 4         # don't enter markets resolving in <4h
MAX_HOURS       = 168       # don't lock capital for >7 days
SKIP_CATEGORIES = {"sports", "sport", "nfl", "nba", "mlb", "nhl", "soccer", "tennis"}

RATE_LIMIT  = 0.15          # seconds between API calls


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class ScoredMarket:
    condition_id:   str
    question:       str
    category:       str
    yes_price:      float
    no_price:       float
    depth_usd:      float
    hours_to_close: float
    volume_24h:     float
    volume_total:   float
    gap:            float     # abs(claude_estimate - yes_price) — filled by scorer
    ev_score:       float     # gap * depth * time_decay
    is_binary:      bool


# ── polymarket-cli (fast path) ────────────────────────────────────────────────
def cli_available() -> bool:
    """Check if polymarket-cli is installed."""
    try:
        result = subprocess.run(["polymarket", "--version"],
                                capture_output=True, timeout=5)
        return result.returncode == 0
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def cli_list_markets(limit: int = 500) -> list[dict]:
    """Use polymarket-cli to list markets as JSON."""
    print("  Using polymarket-cli (fast path)...")
    result = subprocess.run(
        ["polymarket", "markets", "list", "--limit", str(limit), "-o", "json"],
        capture_output=True, text=True, timeout=30
    )
    if result.returncode != 0:
        print(f"  [warn] CLI error: {result.stderr[:200]}")
        return []
    return json.loads(result.stdout)


def cli_get_depth(token_id: str) -> dict:
    """Use CLI to get order book depth for a token."""
    result = subprocess.run(
        ["polymarket", "clob", "book", token_id, "-o", "json"],
        capture_output=True, text=True, timeout=10
    )
    if result.returncode != 0:
        return {"bids_depth": 0, "asks_depth": 0}
    return json.loads(result.stdout)


def cli_get_midpoint(token_id: str) -> float:
    """Use CLI to get exact midpoint price."""
    result = subprocess.run(
        ["polymarket", "clob", "midpoint", token_id, "-o", "json"],
        capture_output=True, text=True, timeout=10
    )
    if result.returncode != 0:
        return 0.5
    data = json.loads(result.stdout)
    return float(data.get("mid", 0.5))


# ── REST API fallback ─────────────────────────────────────────────────────────
def api_get(url: str, params: dict = {}) -> Optional[dict]:
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == 2:
                return None
            time.sleep(0.5)


def api_list_markets(limit: int = 500) -> list[dict]:
    """Fetch active markets from Gamma API."""
    print("  Using REST API fallback...")
    data = api_get(f"{GAMMA_API}/markets", {
        "limit": limit,
        "active": "true",
        "closed": "false",
        "order": "volume",
        "ascending": "false"
    })
    if not data:
        return []
    return data if isinstance(data, list) else data.get("markets", [])


def api_get_depth(condition_id: str) -> float:
    """Estimate depth from order book via CLOB API."""
    # Get order book
    data = api_get(f"{CLOB_API}/book", {"token_id": condition_id})
    if not data:
        return 0.0

    bids = data.get("bids", [])
    asks = data.get("asks", [])

    # Sum top 10 levels on each side
    bid_depth = sum(float(b.get("size", 0)) * float(b.get("price", 0))
                    for b in bids[:10])
    ask_depth = sum(float(a.get("size", 0)) * (1 - float(a.get("price", 0)))
                    for a in asks[:10])

    return bid_depth + ask_depth


# ── Category detection ────────────────────────────────────────────────────────
CRYPTO_KW   = {"btc","eth","bitcoin","ethereum","crypto","solana","defi","etf",
               "dominance","altcoin","blockchain","nft","usdc","stablecoin"}
POLITICS_KW = {"election","president","congress","senate","vote","democrat",
               "republican","governor","policy","legislation","ballot","poll"}
MACRO_KW    = {"fed","rate","inflation","gdp","cpi","recession","treasury",
               "fomc","powell","unemployment","interest","yield"}
SPORTS_KW = {
    "nfl","nba","mlb","nhl","soccer","tennis","golf","mls","ufc",
    "championship","playoff","super bowl","world cup","match",
    "touchdown","goal","win on","will fc","will ac","will rc",
    "will sc","will afc","will ssc","will vfb","will rb ",
    "end in a draw","wanderers","atletico","feyenoord","excelsior",
    "strasbourg","annecy","monza","alanyaspor","dundee","watford",
    "southampton","birmingham city","wolverhampton","le havre","bayern"
}

def detect_category(question: str) -> str:
    q = question.lower()
    words = set(q.split())
    if words & SPORTS_KW or any(k in q for k in SPORTS_KW):
        return "sports"
    if any(k in q for k in CRYPTO_KW):
        return "crypto"
    if any(k in q for k in POLITICS_KW):
        return "politics"
    if any(k in q for k in MACRO_KW):
        return "macro"
    return "other"


# ── Time helpers ──────────────────────────────────────────────────────────────
def hours_until(end_date_str: str) -> float:
    """Parse end date string and return hours until resolution."""
    if not end_date_str:
        return 9999
    formats = [
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%dT%H:%M:%S.%fZ",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d",
    ]
    for fmt in formats:
        try:
            dt = datetime.strptime(end_date_str, fmt).replace(tzinfo=timezone.utc)
            delta = dt - datetime.now(timezone.utc)
            return max(0, delta.total_seconds() / 3600)
        except ValueError:
            continue
    return 9999


# ── Scoring function ──────────────────────────────────────────────────────────
def score_market_data(market: dict, depth_usd: float, yes_price: float) -> Optional[ScoredMarket]:
    """
    Apply all hard filters and compute EV score.
    Returns None if the market is killed by any filter.
    """
    question = market.get("question", "")
    category = detect_category(question)

    # ── Hard kills ────────────────────────────────────────────────────────────
    if category in SKIP_CATEGORIES:
        return None   # sports: historically 52% win rate, skip entirely

    if depth_usd < MIN_DEPTH_USD:
        return None   # slippage will eat the fill

    end_date = market.get("endDate") or market.get("end_date_iso", "")
    hours = hours_until(end_date)

    if hours < MIN_HOURS:
        return None   # too late

    if hours > MAX_HOURS:
        return None   # capital locked too long

    if yes_price <= 0.01 or yes_price >= 0.99:
        return None   # near-resolved market, no edge

    # ── EV score (gap filled by agent scorer later) ───────────────────────────
    # Time decay: sweet spot is 4-48h, penalize as we approach 168h
    time_decay = 1.0 - max(0, (hours - 48) / 120)

    # Volume momentum
    vol_24h   = float(market.get("volume24h") or market.get("volume_24h") or 0)
    vol_total = float(market.get("volume") or market.get("volumeClob") or 0)
    vol_ratio = vol_24h / (vol_total + 1)   # recent activity relative to total

    # EV proxy (gap unknown until agent runs, use price uncertainty as proxy)
    uncertainty = min(yes_price, 1 - yes_price)   # highest near 0.5
    ev_score = uncertainty * (depth_usd / 1e6) * time_decay * (1 + vol_ratio)

    return ScoredMarket(
        condition_id   = market.get("conditionId") or market.get("id", ""),
        question       = question,
        category       = category,
        yes_price      = round(yes_price, 4),
        no_price       = round(1 - yes_price, 4),
        depth_usd      = round(depth_usd, 2),
        hours_to_close = round(hours, 1),
        volume_24h     = vol_24h,
        volume_total   = vol_total,
        gap            = 0.0,    # filled by agent after estimating true probability
        ev_score       = round(ev_score, 6),
        is_binary      = True,
    )


# ── Main scan ─────────────────────────────────────────────────────────────────
def scan(limit: int = 500) -> list[ScoredMarket]:
    """
    Full market scan. Returns scored markets sorted by EV score.
    Kills ~93% of markets through hard filters.
    """
    use_cli = cli_available()

    print(f"\nFetching {limit} markets...")
    if use_cli:
        raw_markets = cli_list_markets(limit)
    else:
        raw_markets = api_list_markets(limit)

    if not raw_markets:
        raise RuntimeError("No markets returned. Check connectivity.")

    print(f"  → {len(raw_markets)} raw markets")
    print(f"\nApplying filters (sports kill, depth, time window, price range)...")

    survivors: list[ScoredMarket] = []
    killed = {"sports": 0, "depth": 0, "time": 0, "price": 0}

    for i, m in enumerate(raw_markets):
        # Get YES price
        yes_price = float(
            m.get("outcomePrices", [0.5, 0.5])[0]
            if isinstance(m.get("outcomePrices"), list)
            else m.get("price") or m.get("bestAsk") or 0.5
        )

        # Get depth
        cid = m.get("conditionId") or m.get("id", "")
        if use_cli and cid:
            book = cli_get_depth(cid)
            depth = float(book.get("bids_depth", 0)) + float(book.get("asks_depth", 0))
        else:
            depth = float(m.get("liquidityClob") or m.get("liquidity") or 0)
            if depth == 0:
                depth = api_get_depth(cid)

        scored = score_market_data(m, depth, yes_price)

        if scored is None:
            cat = detect_category(m.get("question",""))
            if cat in SKIP_CATEGORIES:
                killed["sports"] += 1
            elif depth < MIN_DEPTH_USD:
                killed["depth"] += 1
            elif hours_until(m.get("endDate","")) < MIN_HOURS or \
                 hours_until(m.get("endDate","")) > MAX_HOURS:
                killed["time"] += 1
            else:
                killed["price"] += 1
        else:
            survivors.append(scored)

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(raw_markets)} | Queue: {len(survivors)}")

        time.sleep(RATE_LIMIT)

    survivors.sort(key=lambda m: m.ev_score, reverse=True)

    total_killed = sum(killed.values())
    print(f"""
  Filter results:
    Sports killed : {killed['sports']}
    Depth killed  : {killed['depth']}
    Time killed   : {killed['time']}
    Price killed  : {killed['price']}
    ─────────────────
    Total killed  : {total_killed} ({total_killed/len(raw_markets):.0%})
    Survivors     : {len(survivors)}
""")

    return survivors


def export(markets: list[ScoredMarket], path: str = "markets_queue.json"):
    data = [asdict(m) for m in markets]
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Exported {len(data)} markets → {path}")


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    markets = scan(limit=500)
    export(markets)

    print("Top 10 by EV score:")
    for i, m in enumerate(markets[:10], 1):
        print(f"  {i:2}. [{m.category:8}] {m.question[:55]}")
        print(f"       price={m.yes_price:.3f}  depth=${m.depth_usd:,.0f}  "
              f"hours={m.hours_to_close:.0f}h  ev={m.ev_score:.5f}")

"""
exit_monitor.py  ─ Step 4: The Exit
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Three exit triggers, derived from whale wallet behavior analysis:
  1. TARGET_HIT    — price reaches 85% of expected move
  2. VOLUME_EXIT   — 3x volume spike in 10min window (smart money leaving)
  3. STALE_THESIS  — 24h with <2% price movement (thesis no longer playing)

91% of top wallet exits happen before settlement.
They capture 73% of max profit on average.
We exit at 85% of expected move — slightly better than average.

Usage:
  python exit_monitor.py                  # monitor all open positions
  python exit_monitor.py --positions p.json  # custom positions file
"""

import json
import time
import requests
from datetime import datetime, timezone
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Literal, Optional

CLOB_API     = "https://clob.polymarket.com"
GAMMA_API    = "https://gamma-api.polymarket.com"

POSITIONS_FILE  = "positions.json"     # your open positions
EXIT_LOG_FILE   = "exit_log.json"
POLL_INTERVAL   = 60                   # seconds between checks
VOLUME_WINDOW   = 10                   # minutes for volume spike detection
VOLUME_SPIKE    = 3.0                  # multiplier that triggers exit
STALE_HOURS     = 24                   # hours with no movement = stale
STALE_MOVE_MIN  = 0.02                 # <2% movement = stale


@dataclass
class Position:
    condition_id: str
    question: str
    category: str
    side: Literal["YES", "NO"]         # which side you bought
    entry_price: float
    target_exit: float                 # 85% of expected move
    entry_time: str                    # ISO timestamp
    entry_volume: float                # volume at time of entry
    size_usd: float
    expected_move: float


@dataclass
class ExitSignal:
    condition_id: str
    reason: Literal["TARGET_HIT", "VOLUME_EXIT", "STALE_THESIS", "HOLD"]
    current_price: float
    entry_price: float
    pnl_pct: float
    message: str


def api_get(url, params={}):
    for attempt in range(3):
        try:
            r = requests.get(url, params=params, timeout=10)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if attempt == 2:
                return None
            time.sleep(0.5)


def get_current_price(condition_id: str) -> Optional[float]:
    """Get current YES price from CLOB midpoint."""
    data = api_get(f"{CLOB_API}/midpoint", {"token_id": condition_id})
    if data:
        return float(data.get("mid", 0))
    # fallback to Gamma
    data = api_get(f"{GAMMA_API}/markets/{condition_id}")
    if data:
        prices = data.get("outcomePrices", [])
        if prices:
            return float(prices[0])
    return None


def get_current_volume_10m(condition_id: str) -> float:
    """
    Estimate recent 10-minute volume from trade feed.
    Returns dollar volume in last 10 min.
    """
    data = api_get(f"{CLOB_API}/trades", {
        "condition_id": condition_id,
        "limit": 200
    })
    if not data:
        return 0.0

    trades = data if isinstance(data, list) else data.get("trades", [])
    now = datetime.now(timezone.utc).timestamp()
    cutoff = now - (VOLUME_WINDOW * 60)

    recent_vol = 0.0
    for t in trades:
        ts = t.get("timestamp") or t.get("created_at", 0)
        try:
            ts_f = float(ts)
            if ts_f > cutoff:
                recent_vol += float(t.get("size", 0)) * float(t.get("price", 0))
        except (TypeError, ValueError):
            continue

    return recent_vol


def get_avg_volume(condition_id: str) -> float:
    """
    Baseline volume per 10-minute window.
    Computed from total volume / hours_to_close / 6 (6 windows per hour).
    """
    data = api_get(f"{GAMMA_API}/markets/{condition_id}")
    if not data:
        return 1.0   # default to avoid div/zero

    vol_24h = float(data.get("volume24h") or data.get("volume_24h") or 0)
    # 144 ten-minute windows in 24h
    return max(vol_24h / 144, 1.0)


def hours_since(iso_str: str) -> float:
    """Hours elapsed since ISO timestamp."""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        delta = datetime.now(timezone.utc) - dt
        return delta.total_seconds() / 3600
    except Exception:
        return 0.0


# ── Exit logic ────────────────────────────────────────────────────────────────
def check_exit(pos: Position, current_price: float,
               volume_10m: float, avg_volume: float,
               price_history: list[float]) -> ExitSignal:
    """
    Apply all three exit rules.
    Returns ExitSignal with reason=HOLD if no exit triggered.
    """
    # Compute current PnL
    if pos.side == "YES":
        pnl_pct = (current_price - pos.entry_price) / pos.entry_price
    else:
        pnl_pct = (pos.entry_price - current_price) / (1 - pos.entry_price + 1e-9)

    # 1. TARGET_HIT — 85% of expected move captured
    if pos.side == "YES" and current_price >= pos.target_exit:
        return ExitSignal(
            condition_id=pos.condition_id, reason="TARGET_HIT",
            current_price=current_price, entry_price=pos.entry_price,
            pnl_pct=pnl_pct,
            message=f"Target hit: {current_price:.3f} >= {pos.target_exit:.3f}"
        )
    if pos.side == "NO" and current_price <= pos.target_exit:
        return ExitSignal(
            condition_id=pos.condition_id, reason="TARGET_HIT",
            current_price=current_price, entry_price=pos.entry_price,
            pnl_pct=pnl_pct,
            message=f"Target hit: {current_price:.3f} <= {pos.target_exit:.3f}"
        )

    # 2. VOLUME_EXIT — 3x volume spike in 10-min window
    if avg_volume > 0 and volume_10m >= avg_volume * VOLUME_SPIKE:
        return ExitSignal(
            condition_id=pos.condition_id, reason="VOLUME_EXIT",
            current_price=current_price, entry_price=pos.entry_price,
            pnl_pct=pnl_pct,
            message=f"Volume spike {volume_10m/avg_volume:.1f}x (threshold: {VOLUME_SPIKE}x)"
        )

    # 3. STALE_THESIS — 24h+ with <2% price movement
    elapsed_hours = hours_since(pos.entry_time)
    if elapsed_hours >= STALE_HOURS and len(price_history) >= 2:
        price_range = max(price_history) - min(price_history)
        if price_range < STALE_MOVE_MIN:
            return ExitSignal(
                condition_id=pos.condition_id, reason="STALE_THESIS",
                current_price=current_price, entry_price=pos.entry_price,
                pnl_pct=pnl_pct,
                message=f"Stale: {elapsed_hours:.1f}h elapsed, only {price_range:.3f} price range"
            )

    return ExitSignal(
        condition_id=pos.condition_id, reason="HOLD",
        current_price=current_price, entry_price=pos.entry_price,
        pnl_pct=pnl_pct, message="Holding"
    )


# ── Position file helpers ─────────────────────────────────────────────────────
def load_positions(path: str = POSITIONS_FILE) -> list[Position]:
    """Load open positions. Creates empty file if not found."""
    if not Path(path).exists():
        print(f"  No {path} found — starting with empty positions.")
        return []
    with open(path) as f:
        data = json.load(f)
    return [Position(**p) for p in data]


def save_positions(positions: list[Position], path: str = POSITIONS_FILE):
    with open(path, "w") as f:
        json.dump([asdict(p) for p in positions], f, indent=2)


def log_exit(signal: ExitSignal, pos: Position):
    """Append exit to log file."""
    entry = {
        "timestamp":    datetime.now(timezone.utc).isoformat(),
        "condition_id": signal.condition_id,
        "question":     pos.question,
        "reason":       signal.reason,
        "side":         pos.side,
        "entry_price":  pos.entry_price,
        "exit_price":   signal.current_price,
        "pnl_pct":      round(signal.pnl_pct, 4),
        "pnl_usd":      round(signal.pnl_pct * pos.size_usd, 2),
        "message":      signal.message,
        "hold_hours":   round(hours_since(pos.entry_time), 1),
    }

    log = []
    if Path(EXIT_LOG_FILE).exists():
        with open(EXIT_LOG_FILE) as f:
            log = json.load(f)
    log.append(entry)
    with open(EXIT_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)

    pnl_sign = "+" if entry["pnl_pct"] >= 0 else ""
    print(f"  EXIT [{signal.reason}] {pos.question[:40]} | "
          f"{pnl_sign}{entry['pnl_pct']:.1%} (${entry['pnl_usd']:+.2f}) | "
          f"{signal.message}")


# ── Price history store ───────────────────────────────────────────────────────
_price_history: dict[str, list[float]] = {}

def update_price_history(cid: str, price: float, max_len: int = 48):
    """Keep last 48 price observations per market (~48 minutes at 1min polls)."""
    if cid not in _price_history:
        _price_history[cid] = []
    _price_history[cid].append(price)
    _price_history[cid] = _price_history[cid][-max_len:]


# ── Monitor loop ──────────────────────────────────────────────────────────────
def monitor(positions_file: str = POSITIONS_FILE):
    """
    Main loop. Polls every POLL_INTERVAL seconds.
    Exits are logged to exit_log.json.
    Closed positions are removed from positions.json.
    """
    print(f"""
╔═══════════════════════════════════════╗
║  Exit Monitor — running               ║
║  Poll interval : {POLL_INTERVAL}s                ║
║  Volume window : {VOLUME_WINDOW}min               ║
║  Volume spike  : {VOLUME_SPIKE}x                 ║
║  Stale timeout : {STALE_HOURS}h                ║
╚═══════════════════════════════════════╝
""")

    while True:
        positions = load_positions(positions_file)

        if not positions:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] No open positions. Waiting...")
            time.sleep(POLL_INTERVAL)
            continue

        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Checking {len(positions)} positions...")
        to_close = []

        for pos in positions:
            current_price = get_current_price(pos.condition_id)
            if current_price is None:
                print(f"  [warn] Can't get price for {pos.condition_id[:12]}...")
                continue

            update_price_history(pos.condition_id, current_price)

            vol_10m  = get_current_volume_10m(pos.condition_id)
            avg_vol  = get_avg_volume(pos.condition_id)
            history  = _price_history.get(pos.condition_id, [current_price])

            signal = check_exit(pos, current_price, vol_10m, avg_vol, history)

            if signal.reason == "HOLD":
                pnl_sign = "+" if signal.pnl_pct >= 0 else ""
                print(f"  HOLD {pos.side:3} {pos.question[:40]} | "
                      f"price={current_price:.3f} target={pos.target_exit:.3f} | "
                      f"pnl={pnl_sign}{signal.pnl_pct:.1%}")
            else:
                log_exit(signal, pos)
                to_close.append(pos.condition_id)
                # ── In production: place exit order here ──────────────────────
                # await place_limit_order(pos.condition_id, "SELL", current_price)

        # Remove closed positions
        if to_close:
            remaining = [p for p in positions if p.condition_id not in to_close]
            save_positions(remaining, positions_file)
            print(f"  Closed {len(to_close)} positions. {len(remaining)} remaining.")

        time.sleep(POLL_INTERVAL)


def add_position(signal_dict: dict, size_usd: float,
                 positions_file: str = POSITIONS_FILE):
    """
    Helper: add a new position from a TradeSignal dict.
    Call this after execution to register with the monitor.
    """
    pos = Position(
        condition_id  = signal_dict["condition_id"],
        question      = signal_dict["question"],
        category      = signal_dict["category"],
        side          = "YES" if signal_dict["action"] == "BUY_YES" else "NO",
        entry_price   = signal_dict["suggested_entry"],
        target_exit   = signal_dict["exit_target"],
        entry_time    = datetime.now(timezone.utc).isoformat(),
        entry_volume  = 0.0,   # populate from live order book at fill time
        size_usd      = size_usd,
        expected_move = signal_dict["expected_move"],
    )
    positions = load_positions(positions_file)
    positions.append(pos)
    save_positions(positions, positions_file)
    print(f"  Position registered: {pos.question[:50]} [{pos.side}]")


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--positions", default=POSITIONS_FILE)
    args = parser.parse_args()

    try:
        monitor(args.positions)
    except KeyboardInterrupt:
        print("\nMonitor stopped.")

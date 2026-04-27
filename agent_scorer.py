import os
import json
import time
import requests
from dataclasses import dataclass, asdict
from typing import Literal

from dotenv import load_dotenv
load_dotenv()

ANTHROPIC_MODEL   = "claude-sonnet-4-5"
MAX_TOKENS        = 1000
MIN_GAP_TO_ACT    = 0.07
MIN_KELLY         = 0.02
MAX_KELLY         = 0.25
MIN_CONFIDENCE    = 0.50
AGENT_DELAY       = 0.3


@dataclass
class AgentSignal:
    agent: str
    action: Literal["BUY_YES", "BUY_NO", "SKIP"]
    confidence: float
    p_win: float
    reasoning: str
    suggested_entry: float
    true_probability: float


@dataclass
class TradeSignal:
    condition_id: str
    question: str
    category: str
    action: Literal["BUY_YES", "BUY_NO", "SKIP"]
    size_multiplier: float
    kelly_fraction: float
    avg_confidence: float
    avg_p_win: float
    suggested_entry: float
    exit_target: float
    volume_exit_multiplier: float
    expected_move: float
    agents: list
    four_checks_passed: int


def get_crypto_prices() -> dict:
    """Fetch real-time crypto prices from CoinGecko (free, no key needed)."""
    try:
        r = requests.get(
            "https://api.coingecko.com/api/v3/simple/price",
            params={"ids": "bitcoin,ethereum,solana", "vs_currencies": "usd"},
            timeout=10
        )
        data = r.json()
        return {
            "BTC": data.get("bitcoin", {}).get("usd", 0),
            "ETH": data.get("ethereum", {}).get("usd", 0),
            "SOL": data.get("solana", {}).get("usd", 0),
        }
    except Exception as e:
        print(f"  [warn] Could not fetch crypto prices: {e}")
        return {"BTC": 0, "ETH": 0, "SOL": 0}


def kelly_size(p_win, market_price, bankroll, cap=MAX_KELLY):
    b = (1 / max(market_price, 0.001)) - 1
    q = 1 - p_win
    f_star = (p_win * b - q) / b
    if f_star <= 0:
        return 0.0, f_star
    f_capped = min(f_star, cap)
    return round(bankroll * f_capped, 2), round(f_capped, 4)


def call_claude(system, user):
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set")
    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01"
        },
        json={
            "model": ANTHROPIC_MODEL,
            "max_tokens": MAX_TOKENS,
            "system": system,
            "messages": [{"role": "user", "content": user}]
        }
    )
    response.raise_for_status()
    return response.json()["content"][0]["text"]


def parse_json(raw, default_price):
    clean = raw.strip()
    for fence in ["```json", "```"]:
        clean = clean.removeprefix(fence).removesuffix(fence).strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return {"action": "SKIP", "confidence": 0.0, "p_win": 0.5,
                "reasoning": "parse_error", "suggested_entry": default_price,
                "true_probability": default_price}


def run_four_checks(market, crypto_prices):
    prices_str = f"BTC=${crypto_prices['BTC']:,.0f}, ETH=${crypto_prices['ETH']:,.0f}, SOL=${crypto_prices['SOL']:,.2f}"

    system = """You are a pre-trade validation engine for prediction markets.
Run 4 checks. Respond ONLY with JSON (no markdown):
{
  "base_rate": {"pass": true/false, "note": "one line"},
  "news": {"pass": true/false, "note": "has news changed outlook in 6h?"},
  "whale": {"pass": true/false, "note": "would smart money be here?"},
  "disposition": {"pass": true/false, "note": "is crowd making cognitive error?"},
  "checks_passed": 0-4,
  "proceed": true/false
}
proceed = true if checks_passed >= 2"""

    user = f"""Market: {market.get('question','')}
Category: {market.get('category','unknown')}
YES price: {market.get('yes_price',0.5):.3f}
Volume 24h: ${market.get('volume_24h',0):,.0f}
Hours to close: {market.get('hours_to_close',0):.0f}h
Current crypto prices: {prices_str}
Run 4 checks. JSON only."""

    raw = call_claude(system, user)
    return parse_json(raw, market.get("yes_price", 0.5))


def agent_arbitrage(market, crypto_prices):
    prices_str = f"BTC=${crypto_prices['BTC']:,.0f}, ETH=${crypto_prices['ETH']:,.0f}, SOL=${crypto_prices['SOL']:,.2f}"

    system = """You are an arbitrage agent for prediction market trading.
Estimate the true probability using REAL current prices provided.
Find gaps vs current market price.

Respond ONLY with JSON:
{
  "action": "BUY_YES"|"BUY_NO"|"SKIP",
  "confidence": 0.0-1.0,
  "p_win": 0.0-1.0,
  "true_probability": 0.0-1.0,
  "suggested_entry": 0.0-1.0,
  "reasoning": "max 15 words"
}

BUY_YES only if true_probability > YES_price + 0.07
BUY_NO only if true_probability < YES_price - 0.07
Use the real crypto prices to assess probability accurately."""

    user = f"""Market: {market.get('question','')}
YES price: {market.get('yes_price',0.5):.4f}
Hours: {market.get('hours_to_close',0):.1f}h
Volume: ${market.get('volume_total',0):,.0f}
Category: {market.get('category','unknown')}
REAL current prices: {prices_str}
JSON only."""

    raw = call_claude(system, user)
    obj = parse_json(raw, market.get("yes_price", 0.5))
    return AgentSignal(
        agent="arbitrage", action=obj.get("action","SKIP"),
        confidence=float(obj.get("confidence",0)), p_win=float(obj.get("p_win",0.5)),
        reasoning=obj.get("reasoning","")[:80],
        suggested_entry=float(obj.get("suggested_entry", market.get("yes_price",0.5))),
        true_probability=float(obj.get("true_probability",0.5))
    )


def agent_convergence(market, crypto_prices):
    prices_str = f"BTC=${crypto_prices['BTC']:,.0f}, ETH=${crypto_prices['ETH']:,.0f}, SOL=${crypto_prices['SOL']:,.2f}"
    vol_24h = market.get('volume_24h',0)
    vol_total = market.get('volume_total',1)

    system = """You are a convergence agent for prediction market trading.
Identify markets with momentum toward resolution.

Respond ONLY with JSON:
{
  "action": "BUY_YES"|"BUY_NO"|"SKIP",
  "confidence": 0.0-1.0,
  "p_win": 0.0-1.0,
  "true_probability": 0.0-1.0,
  "suggested_entry": 0.0-1.0,
  "reasoning": "max 15 words"
}

Prefer markets 4-48h from resolution with clear momentum.
Use real crypto prices to assess direction."""

    user = f"""Market: {market.get('question','')}
YES price: {market.get('yes_price',0.5):.4f}
Hours: {market.get('hours_to_close',0):.1f}h
Volume 24h: ${vol_24h:,.0f} ({vol_24h/max(vol_total,1):.1%} of total)
Category: {market.get('category','unknown')}
REAL current prices: {prices_str}
JSON only."""

    raw = call_claude(system, user)
    obj = parse_json(raw, market.get("yes_price", 0.5))
    return AgentSignal(
        agent="convergence", action=obj.get("action","SKIP"),
        confidence=float(obj.get("confidence",0)), p_win=float(obj.get("p_win",0.5)),
        reasoning=obj.get("reasoning","")[:80],
        suggested_entry=float(obj.get("suggested_entry", market.get("yes_price",0.5))),
        true_probability=float(obj.get("true_probability",0.5))
    )


def agent_whale_copy(market, wallet_registry):
    category  = market.get("category", "other")
    yes_price = market.get("yes_price", 0.5)

    specialists = sorted(
        [
            (addr, data) for addr, data in wallet_registry.items()
            if data.get("best_category") == category
            or data.get("category_win_rates", {}).get(category, 0) > 0.72
        ],
        key=lambda x: x[1].get("category_win_rates", {}).get(
            category, x[1].get("win_rate", 0)),
        reverse=True
    )[:10]

    specialist_summary = [
        {
            "addr": addr[:10]+"...",
            "cat_win_rate": round(data.get("category_win_rates",{}).get(
                            category, data.get("win_rate",0)), 3),
            "total_pnl": data.get("total_pnl", 0),
        }
        for addr, data in specialists
    ]

    system = """You are a whale-copy agent for prediction market trading.
You have data on wallets that SPECIALIZE in this market category.
Infer what direction smart money would position.

Respond ONLY with JSON:
{
  "action": "BUY_YES"|"BUY_NO"|"SKIP",
  "confidence": 0.0-1.0,
  "p_win": 0.0-1.0,
  "true_probability": 0.0-1.0,
  "suggested_entry": 0.0-1.0,
  "reasoning": "max 15 words"
}

SKIP if no specialist data available."""

    user = f"""Market: {market.get('question','')}
Category: {category}
YES price: {yes_price:.4f}
Hours: {market.get('hours_to_close',0):.1f}h

Category specialists ({len(specialists)} found):
{json.dumps(specialist_summary[:5], indent=2)}

JSON only."""

    raw = call_claude(system, user)
    obj = parse_json(raw, yes_price)
    return AgentSignal(
        agent="whale_copy", action=obj.get("action","SKIP"),
        confidence=float(obj.get("confidence",0)), p_win=float(obj.get("p_win",0.5)),
        reasoning=obj.get("reasoning","")[:80],
        suggested_entry=float(obj.get("suggested_entry", yes_price)),
        true_probability=float(obj.get("true_probability",0.5))
    )


def consensus(signals, four_checks):
    buy_yes = [s for s in signals if s.action=="BUY_YES" and s.confidence>=MIN_CONFIDENCE]
    buy_no  = [s for s in signals if s.action=="BUY_NO"  and s.confidence>=MIN_CONFIDENCE]
    checks_gate = 1.0 if four_checks.get("checks_passed",0) >= 2 else 0.5

    if len(buy_yes) >= 2:
        return "BUY_YES", 1.0*checks_gate, buy_yes
    if len(buy_no) >= 2:
        return "BUY_NO",  1.0*checks_gate, buy_no
    if len(buy_yes) == 1 and len(buy_no) == 0:
        return "BUY_YES", 0.5*checks_gate, buy_yes
    if len(buy_no) == 1 and len(buy_yes) == 0:
        return "BUY_NO",  0.5*checks_gate, buy_no
    return "SKIP", 0.0, []


def _skip(market):
    return TradeSignal(
        condition_id=market.get("condition_id",""), question=market.get("question",""),
        category=market.get("category","other"), action="SKIP", size_multiplier=0.0,
        kelly_fraction=0.0, avg_confidence=0.0, avg_p_win=0.5, suggested_entry=0.0,
        exit_target=0.0, volume_exit_multiplier=3.0, expected_move=0.0,
        agents=[], four_checks_passed=0
    )


def score_market(market, wallet_registry, bankroll=1000.0, crypto_prices=None):
    if crypto_prices is None:
        crypto_prices = {"BTC": 0, "ETH": 0, "SOL": 0}

    yes_price = market.get("yes_price", 0.5)
    q = market.get("question","")[:60]
    print(f"\n  [{market.get('category','?'):8}] {q}...")

    four_checks = run_four_checks(market, crypto_prices)
    checks_passed = four_checks.get("checks_passed", 0)
    print(f"    4-checks: {checks_passed}/4", end="")
    if four_checks.get("checks_passed", 0) < 2:
        print(" → SKIP"); return _skip(market)
    print()
    time.sleep(AGENT_DELAY)

    signals = []
    for fn, args in [(agent_arbitrage, (market, crypto_prices)),
                     (agent_convergence,(market, crypto_prices)),
                     (agent_whale_copy, (market, wallet_registry))]:
        sig = fn(*args)
        signals.append(sig)
        icon = "✓" if sig.action != "SKIP" else "–"
        print(f"    {icon} [{sig.agent:12}] {sig.action:8} conf={sig.confidence:.2f} | {sig.reasoning[:50]}")
        time.sleep(AGENT_DELAY)

    action, size_mult, active = consensus(signals, four_checks)
    if action == "SKIP":
        print("    → SKIP (no consensus)"); return _skip(market)

    avg_true_prob = sum(s.true_probability for s in active) / len(active)
    gap = abs(avg_true_prob - yes_price)
    if gap < MIN_GAP_TO_ACT:
        print(f"    → SKIP (gap={gap:.3f} too thin)"); return _skip(market)

    avg_p_win = sum(s.p_win for s in active) / len(active)
    entry = yes_price if action=="BUY_YES" else market.get("no_price", 1-yes_price)
    dollar_size, kelly_frac = kelly_size(avg_p_win, entry, bankroll)

    if kelly_frac < MIN_KELLY:
        print(f"    → SKIP (kelly={kelly_frac:.3f} too small)"); return _skip(market)

    expected_move = (avg_true_prob - yes_price) if action=="BUY_YES" else (yes_price - avg_true_prob)
    exit_target = (yes_price + expected_move*0.85) if action=="BUY_YES" \
                  else (yes_price - expected_move*0.85)
    avg_conf = sum(s.confidence for s in active) / len(active)

    size_label = {1.0:"FULL",0.75:"3/4",0.5:"HALF"}.get(size_mult, f"{size_mult:.0%}")
    print(f"    → {action} [{size_label}] entry={entry:.3f} exit={exit_target:.3f} "
          f"kelly={kelly_frac:.3f} gap={gap:.3f}")

    return TradeSignal(
        condition_id=market.get("condition_id",""), question=market.get("question",""),
        category=market.get("category","other"), action=action,
        size_multiplier=size_mult, kelly_fraction=kelly_frac,
        avg_confidence=round(avg_conf,4), avg_p_win=round(avg_p_win,4),
        suggested_entry=round(entry,4), exit_target=round(exit_target,4),
        volume_exit_multiplier=3.0, expected_move=round(expected_move,4),
        agents=signals, four_checks_passed=checks_passed
    )


def score_all(markets, wallet_registry, bankroll=1000.0):
    # Fetch real crypto prices once for the whole run
    print("\n  Fetching real-time crypto prices...")
    crypto_prices = get_crypto_prices()
    print(f"  BTC=${crypto_prices['BTC']:,.0f}  ETH=${crypto_prices['ETH']:,.0f}  SOL=${crypto_prices['SOL']:,.2f}")

    results = []
    for i, m in enumerate(markets):
        print(f"\n[{i+1}/{len(markets)}]", end="")
        sig = score_market(m, wallet_registry, bankroll, crypto_prices)
        if sig.action != "SKIP":
            results.append(sig)
    return results


def export_signals(signals, path="signals.json"):
    out = sorted(
        [asdict(s) for s in signals],
        key=lambda x: x["avg_confidence"] * x["size_multiplier"], reverse=True
    )
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nExported {len(out)} signals → {path}")


if __name__ == "__main__":
    import sys
    for fname in ["markets_queue.json"]:
        if not __import__("pathlib").Path(fname).exists():
            print(f"Missing {fname}. Run pipeline.py first."); sys.exit(1)

    with open("markets_queue.json") as f: markets = json.load(f)
    registry = {}
    if __import__("pathlib").Path("wallet_registry.json").exists():
        with open("wallet_registry.json") as f: registry = json.load(f)

    signals = score_all(markets[:50], registry, bankroll=1000.0)
    export_signals(signals)
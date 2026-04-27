"""
math_engine.py  — The Three Formulas
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Bayes (1763) + Kelly (1956) + Black-Scholes (1973)

Wraps around agent_scorer.py signals and sharpens them:
  1. Bayes    — updates agent probability estimate with news events
  2. B-S      — checks implied vol, finds where market prices risk wrong
  3. Kelly    — sizes position from Bayesian-updated probability

Usage:
  from math_engine import sharpen_signal
  sharpened = sharpen_signal(signal, bankroll=100)
"""

import math
import json
from dataclasses import dataclass, asdict
from typing import Optional

try:
    from scipy.stats import norm
    from scipy.optimize import brentq
    import numpy as np
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("[warn] scipy not installed — Black-Scholes disabled")
    print("  pip install scipy numpy")


# ── Formula 1: Bayes ──────────────────────────────────────────────────────────
def bayes_update(prior: float,
                 p_evidence_given_true: float,
                 p_evidence_given_false: float) -> float:
    """
    Update probability after observing new evidence.

    prior                  : starting probability (0-1)
    p_evidence_given_true  : P(evidence | YES is correct)
    p_evidence_given_false : P(evidence | NO is correct)

    Returns updated posterior probability.
    """
    p_evidence = (p_evidence_given_true * prior) + \
                 (p_evidence_given_false * (1 - prior))

    if p_evidence == 0:
        return prior

    posterior = (p_evidence_given_true * prior) / p_evidence
    return max(0.0, min(1.0, posterior))


def chain_bayes(prior: float, news_events: list[tuple]) -> float:
    """
    Apply multiple Bayesian updates in sequence.
    Each event is (p_evidence_given_yes, p_evidence_given_no).
    """
    prob = prior
    for p_yes, p_no in news_events:
        prob = bayes_update(prob, p_yes, p_no)
    return prob


# ── Formula 2: Black-Scholes (binary/digital) ─────────────────────────────────
def binary_bs_price(S: float, K: float, T: float,
                    r: float, sigma: float) -> float:
    """
    Price a binary option that pays $1 if S > K at expiry.

    S     : current probability estimate
    K     : strike (usually 0.5)
    T     : time to expiry in years
    r     : risk-free rate (0 for short markets)
    sigma : volatility
    """
    if not SCIPY_AVAILABLE:
        return S  # fallback

    if T <= 0:
        return 1.0 if S > K else 0.0

    if S <= 0 or K <= 0:
        return 0.0

    try:
        d2 = (math.log(S / K) + (r - 0.5 * sigma ** 2) * T) / \
             (sigma * math.sqrt(T))
        price = math.exp(-r * T) * norm.cdf(d2)
        return float(price)
    except (ValueError, ZeroDivisionError):
        return S


def implied_vol(market_price: float, S: float, K: float,
                T: float, r: float = 0.0) -> Optional[float]:
    """
    Solve for implied volatility given market price.
    Returns None if no solution found.
    """
    if not SCIPY_AVAILABLE:
        return None

    if T <= 0 or market_price <= 0 or market_price >= 1:
        return None

    def objective(sigma):
        return binary_bs_price(S, K, T, r, sigma) - market_price

    try:
        iv = brentq(objective, 0.01, 10.0, maxiter=100)
        return float(iv)
    except (ValueError, RuntimeError):
        return None


def vol_surface_edge(contracts: list[tuple]) -> list[dict]:
    """
    Find implied vol inconsistencies across multiple timeframes
    on the same underlying event.

    contracts: list of (price, days_to_expiry) tuples
    Returns list of edges sorted by size.
    """
    if not SCIPY_AVAILABLE:
        return []

    vols = []
    for price, days in contracts:
        T = days / 365
        iv = implied_vol(price, price, K=0.5, T=T)
        if iv is not None:
            vols.append((days, price, iv))

    if not vols:
        return []

    avg_iv = sum(v[2] for v in vols) / len(vols)

    edges = []
    for days, price, iv in vols:
        T = days / 365
        fair = binary_bs_price(price, 0.5, T, 0, avg_iv)
        edges.append({
            "days":          days,
            "market_price":  round(price, 4),
            "implied_vol":   round(iv, 4),
            "avg_iv":        round(avg_iv, 4),
            "fair_price":    round(fair, 4),
            "edge_cents":    round((fair - price) * 100, 2),
            "overpriced":    fair < price,
        })

    return sorted(edges, key=lambda x: abs(x["edge_cents"]), reverse=True)


# ── Formula 3: Kelly (proper implementation) ──────────────────────────────────
def kelly_fraction(p_win: float, market_price: float) -> float:
    """
    f* = (b*p - q) / b
    b = net odds = (1 - price) / price
    """
    if market_price <= 0 or market_price >= 1:
        return 0.0

    b = (1.0 - market_price) / market_price
    q = 1.0 - p_win
    f = (b * p_win - q) / b
    return max(0.0, f)


def position_size(p_win: float, market_price: float,
                  bankroll: float,
                  fraction: float = 0.25) -> dict:
    """
    Quarter-Kelly position sizing (default).

    Returns full breakdown: full Kelly %, quarter Kelly $, shares.
    """
    f_full   = kelly_fraction(p_win, market_price)
    f_used   = f_full * fraction
    dollars  = bankroll * f_used
    shares   = dollars / market_price if market_price > 0 else 0

    return {
        "full_kelly_pct":      round(f_full, 4),
        "used_fraction":       fraction,
        "bet_fraction":        round(f_used, 4),
        "position_usd":        round(dollars, 2),
        "shares":              round(shares, 1),
        "max_loss":            round(dollars, 2),
        "max_gain":            round(dollars / market_price * (1 - market_price), 2),
        "expected_value":      round(p_win * (1 - market_price) - (1 - p_win) * market_price, 4),
    }


# ── Combined pipeline ─────────────────────────────────────────────────────────
@dataclass
class SharpenedSignal:
    # Original
    question:          str
    category:          str
    action:            str
    market_price:      float
    hours_to_close:    float

    # Bayes
    agent_probability: float      # what agents estimated
    bayesian_prob:     float      # after any news updates
    bayes_edge:        float      # bayesian_prob - market_price

    # Black-Scholes
    implied_vol:       Optional[float]
    fair_price_bs:     Optional[float]
    bs_edge_cents:     Optional[float]
    vol_signal:        str        # "UNDERPRICED_RISK" | "OVERPRICED_RISK" | "FAIR"

    # Kelly
    full_kelly_pct:    float
    position_usd:      float
    max_gain_usd:      float
    expected_value:    float

    # Decision
    trade:             str        # "BUY_YES" | "BUY_NO" | "PASS"
    conviction:        str        # "HIGH" | "MEDIUM" | "LOW"
    reasoning:         str


def sharpen_signal(signal: dict,
                   bankroll: float = 100.0,
                   news_events: list[tuple] = None,
                   kelly_fraction_used: float = 0.25) -> SharpenedSignal:
    """
    Take an agent_scorer signal and sharpen it with all three formulas.

    signal       : dict from signals.json
    bankroll     : your total bankroll in USD
    news_events  : optional list of (p_yes, p_no) tuples for Bayes updates
    kelly_fraction_used : 0.25 = quarter Kelly (recommended)
    """
    question    = signal.get("question", "")
    category    = signal.get("category", "other")
    action      = signal.get("action", "SKIP")
    agent_prob  = signal.get("avg_p_win", 0.5)
    entry_price = signal.get("suggested_entry", 0.5)
    hours       = signal.get("hours_to_close", 24)

    if action == "SKIP":
        return SharpenedSignal(
            question=question, category=category, action="SKIP",
            market_price=entry_price, hours_to_close=hours,
            agent_probability=agent_prob, bayesian_prob=agent_prob,
            bayes_edge=0, implied_vol=None, fair_price_bs=None,
            bs_edge_cents=None, vol_signal="N/A",
            full_kelly_pct=0, position_usd=0, max_gain_usd=0,
            expected_value=0, trade="PASS", conviction="LOW",
            reasoning="Agent scored SKIP"
        )

    # ── Step 1: Bayes ─────────────────────────────────────────────────────────
    bayesian_prob = chain_bayes(agent_prob, news_events or [])
    bayes_edge    = bayesian_prob - entry_price

    # ── Step 2: Black-Scholes ─────────────────────────────────────────────────
    T = hours / 8760  # hours to years
    iv = implied_vol(entry_price, bayesian_prob, K=0.5, T=T)

    fair_bs    = None
    bs_edge    = None
    vol_signal = "UNAVAILABLE"

    if iv is not None and SCIPY_AVAILABLE:
        # Use historical vol baseline: crypto ~1.5, politics ~0.8, other ~0.5
        hist_vol = {"crypto": 1.5, "politics": 0.8, "macro": 0.9}.get(category, 0.6)
        fair_bs  = binary_bs_price(bayesian_prob, 0.5, T, 0, hist_vol)
        bs_edge  = (fair_bs - entry_price) * 100

        if iv < hist_vol * 0.7:
            vol_signal = "UNDERPRICED_RISK"   # market thinks this is more certain than it is
        elif iv > hist_vol * 1.3:
            vol_signal = "OVERPRICED_RISK"    # market thinks this is riskier than it is
        else:
            vol_signal = "FAIR"

    # ── Step 3: Kelly ─────────────────────────────────────────────────────────
    sizing = position_size(bayesian_prob, entry_price, bankroll, kelly_fraction_used)

    # ── Decision ──────────────────────────────────────────────────────────────
    if bayes_edge > 0.07 and sizing["full_kelly_pct"] > 0.05:
        trade = action
    elif bayes_edge < -0.05:
        trade = "PASS"  # Bayes flipped it — don't trade
    else:
        trade = action

    # Conviction
    if bayes_edge > 0.15 and sizing["full_kelly_pct"] > 0.15:
        conviction = "HIGH"
    elif bayes_edge > 0.07 and sizing["full_kelly_pct"] > 0.05:
        conviction = "MEDIUM"
    else:
        conviction = "LOW"

    # Reasoning
    parts = [
        f"Agent est. {agent_prob:.0%} → Bayes {bayesian_prob:.0%}",
        f"Edge {bayes_edge:+.1%} vs market {entry_price:.0%}",
        f"Kelly {sizing['full_kelly_pct']:.1%} → ${sizing['position_usd']:.2f}",
    ]
    if vol_signal not in ("UNAVAILABLE", "FAIR", "N/A"):
        parts.append(f"Vol: {vol_signal}")
    reasoning = " | ".join(parts)

    return SharpenedSignal(
        question        = question,
        category        = category,
        action          = action,
        market_price    = entry_price,
        hours_to_close  = hours,
        agent_probability = agent_prob,
        bayesian_prob   = round(bayesian_prob, 4),
        bayes_edge      = round(bayes_edge, 4),
        implied_vol     = round(iv, 4) if iv else None,
        fair_price_bs   = round(fair_bs, 4) if fair_bs else None,
        bs_edge_cents   = round(bs_edge, 2) if bs_edge else None,
        vol_signal      = vol_signal,
        full_kelly_pct  = sizing["full_kelly_pct"],
        position_usd    = sizing["position_usd"],
        max_gain_usd    = sizing["max_gain"],
        expected_value  = sizing["expected_value"],
        trade           = trade,
        conviction      = conviction,
        reasoning       = reasoning,
    )


def sharpen_all(signals_path: str = "signals.json",
                bankroll: float = 100.0) -> list[SharpenedSignal]:
    """Load signals.json and sharpen every signal."""
    try:
        with open(signals_path) as f:
            signals = json.load(f)
    except FileNotFoundError:
        print(f"No {signals_path} found. Run pipeline.py first.")
        return []

    results = []
    for s in signals:
        sharpened = sharpen_signal(s, bankroll=bankroll)
        results.append(sharpened)

    results.sort(key=lambda x: (
        {"HIGH": 3, "MEDIUM": 2, "LOW": 1}.get(x.conviction, 0),
        x.bayes_edge
    ), reverse=True)

    return results


def print_sharpened(signals: list[SharpenedSignal]):
    print(f"""
{'═'*65}
  SHARPENED SIGNALS  (Bayes + Black-Scholes + Kelly)
{'═'*65}""")

    for i, s in enumerate(signals, 1):
        if s.trade == "PASS":
            continue
        vol_note = f"  Vol: {s.vol_signal}" if s.vol_signal not in ("FAIR","UNAVAILABLE","N/A") else ""
        print(f"""
  {i}. [{s.trade:8}] [{s.conviction:6}] [{s.category:8}]
     {s.question[:65]}
     Market: {s.market_price:.3f}  →  Bayes: {s.bayesian_prob:.3f}  Edge: {s.bayes_edge:+.1%}
     Kelly:  {s.full_kelly_pct:.1%} full  →  Bet: ${s.position_usd:.2f}  MaxGain: ${s.max_gain_usd:.2f}
     EV:     {s.expected_value:+.4f}{vol_note}
     {s.reasoning}""")

    print(f"\n{'─'*65}")


# ── Entry ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--bankroll", type=float, default=100.0)
    parser.add_argument("--signals",  default="signals.json")
    args = parser.parse_args()

    print(f"Installing scipy if needed...")

    sharpened = sharpen_all(args.signals, args.bankroll)
    print_sharpened(sharpened)

    # Export
    out = [asdict(s) for s in sharpened]
    with open("sharpened_signals.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nExported → sharpened_signals.json")

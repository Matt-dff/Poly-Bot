
from dotenv import load_dotenv
load_dotenv()

"""


pipeline.py  ─ Master Orchestrator
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Full workflow:
  Step 0  wallet_analyzer.py  — offline wallet ranking from poly_data CSV
  Step 1  market_scanner.py   — scan 500 markets, filter to ~30 survivors
  Step 2  agent_scorer.py     — 4 checks + 3 agents + consensus + Kelly
  Step 3  exit_monitor.py     — 3 exit triggers running in background

Usage:
  python pipeline.py                      # full run
  python pipeline.py --skip-wallet-scan   # reuse existing wallet data
  python pipeline.py --score 20           # score only 20 markets (cheap test ~$0.08)
  python pipeline.py --bankroll 800       # set bankroll for Kelly sizing
  python pipeline.py --monitor-only       # just run exit monitor

Cost per run:
  Each market = 4 API calls ~$0.004
  50 markets ≈ $0.20 | 200 markets ≈ $0.80

Requirements:
  pip install requests polars
  export ANTHROPIC_API_KEY=sk-ant-...
  Optional: cargo install polymarket-cli  (faster scanning)
"""

import argparse, json, os, sys, time, subprocess
from datetime import datetime
from pathlib import Path

WALLETS_FILE   = "top_wallets.json"
REGISTRY_FILE  = "wallet_registry.json"
QUEUE_FILE     = "markets_queue.json"
SIGNALS_FILE   = "signals.json"
POSITIONS_FILE = "positions.json"


def check_env():
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not key or not key.startswith("sk-"):
        print("✗ ANTHROPIC_API_KEY not set\n  export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)
    print(f"✓ API key ({key[:12]}...)")
    try:
        import polars; print("✓ polars")
    except ImportError:
        print("✗ polars missing — pip install polars"); sys.exit(1)
    try:
        r = subprocess.run(["polymarket","--version"], capture_output=True, timeout=5)
        print("✓ polymarket-cli (fast mode)" if r.returncode==0
              else "~ polymarket-cli not found (REST fallback)")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("~ polymarket-cli not found (REST fallback)")
    for p in ["poly_data/processed/trades.csv","processed/trades.csv","trades.csv"]:
        if Path(p).exists():
            print(f"✓ poly_data CSV → {p}"); return p
    print("~ poly_data CSV not found\n"
          "  git clone https://github.com/warproxxx/poly_data\n"
          "  cd poly_data && uv run python update_utils/process_live.py")
    return None


def banner():
    print("""
╔══════════════════════════════════════════════════════════╗
║    Polymarket Multi-Agent Pipeline                       ║
║    Step 0  Wallet Analyzer  (poly_data, 86M trades)      ║
║    Step 1  Market Scanner   (500 → ~30, ruthless filter) ║
║    Step 2  Agent Scorer     (4 checks + 3 agents)        ║
║    Step 3  Exit Monitor     (3 triggers, 24/7)           ║
╚══════════════════════════════════════════════════════════╝
""")


def step0_run(csv_path):
    print(f"\n{'━'*58}\nSTEP 0: Wallet Analysis\n{'━'*58}")
    from wallet_analyzer import run
    run(csv_path)
    with open(REGISTRY_FILE) as f:
        return json.load(f)


def step0_skip():
    print(f"\n{'━'*58}\nSTEP 0: Loading existing wallet registry\n{'━'*58}")
    if not Path(REGISTRY_FILE).exists():
        print(f"✗ {REGISTRY_FILE} missing. Run without --skip-wallet-scan first.")
        sys.exit(1)
    with open(REGISTRY_FILE) as f:
        reg = json.load(f)
    print(f"✓ {len(reg)} wallets loaded"); return reg


def step1_scan(max_markets):
    print(f"\n{'━'*58}\nSTEP 1: Market Scanner ({max_markets} markets)\n{'━'*58}")
    from market_scanner import scan, export
    markets = scan(limit=max_markets)
    export(markets, QUEUE_FILE)
    return markets


def step2_score(markets, registry, bankroll, max_score):
    print(f"\n{'━'*58}\nSTEP 2: Agent Scorer\n{'━'*58}")
    from agent_scorer import score_all, export_signals
    subset = [m if isinstance(m, dict) else vars(m) for m in markets[:max_score]]
    reg_dict = registry if isinstance(registry, dict) else {w["address"]:w for w in registry}
    print(f"  Markets: {len(subset)} | Bankroll: ${bankroll:,.2f} | "
          f"Est. cost: ~${len(subset)*0.004:.2f}")
    signals = score_all(subset, reg_dict, bankroll=bankroll)
    export_signals(signals, SIGNALS_FILE)
    return signals


def step3_launch():
    print(f"\n{'━'*58}\nSTEP 3: Exit Monitor\n{'━'*58}")
    proc = subprocess.Popen(
        [sys.executable, "exit_monitor.py", "--positions", POSITIONS_FILE],
        stdout=open("exit_monitor.log","a"), stderr=subprocess.STDOUT
    )
    print(f"  PID {proc.pid} | logs → exit_monitor.log")
    return proc


def print_summary(signals):
    if not signals:
        print("\n  No actionable signals.\n"); return
    buy_yes = [s for s in signals if s.action=="BUY_YES"]
    buy_no  = [s for s in signals if s.action=="BUY_NO"]
    ranked  = sorted(signals,
        key=lambda s: s.avg_confidence * s.size_multiplier * (1 + s.four_checks_passed/4),
        reverse=True)
    print(f"""
{'═'*60}
  SIGNALS  {datetime.now().strftime('%Y-%m-%d %H:%M')}
  Total: {len(signals)}  |  YES: {len(buy_yes)}  |  NO: {len(buy_no)}
{'─'*60}""")
    for i, s in enumerate(ranked[:10], 1):
        sz = "FULL" if s.size_multiplier>=1.0 else "HALF"
        print(f"  {i:2}. [{s.action:8}][{sz}][{s.category:8}] "
              f"checks={s.four_checks_passed}/4 conf={s.avg_confidence:.2f}")
        print(f"      {s.question[:68]}")
        print(f"      entry={s.suggested_entry:.3f}  exit={s.exit_target:.3f}  "
              f"kelly={s.kelly_fraction:.3f}  Δ={s.expected_move:.1%}\n")
    print(f"{'─'*60}\n  Full results → {SIGNALS_FILE}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-wallet-scan", action="store_true")
    parser.add_argument("--markets", type=int, default=500)
    parser.add_argument("--score",   type=int, default=50)
    parser.add_argument("--bankroll",type=float, default=1000.0)
    parser.add_argument("--monitor-only", action="store_true")
    parser.add_argument("--no-monitor",   action="store_true")
    args = parser.parse_args()

    banner()
    csv_path = check_env()
    t0 = time.time()

    if args.monitor_only:
        step3_launch()
        try:
            while True: time.sleep(60)
        except KeyboardInterrupt:
            pass
        return

    # Step 0
    if args.skip_wallet_scan:
        registry = step0_skip()
    elif csv_path:
        registry = step0_run(csv_path)
    else:
        print("\n[warn] No poly_data CSV — whale copy agent will have no data.")
        registry = {}

    # Step 1
    markets = step1_scan(args.markets)

    # Step 2
    signals = step2_score(markets, registry, args.bankroll, args.score)

    print(f"\n  ⏱  {time.time()-t0:.0f}s total")
    print_summary(signals)

    if not args.no_monitor:
        step3_launch()

    print(f"✓ Done.\n"
          f"  To register a filled position:\n"
          f"    from exit_monitor import add_position\n"
          f"    add_position(signal_dict, size_usd=100.0)\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Full debug scan to see all 30 coins."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import yaml
from src.engine_v2 import ScreeningEngineV2


def main():
    config = yaml.safe_load(open("config.yaml"))
    engine = ScreeningEngineV2(config, cache_dir="data")
    print("🔍 Running full debug scan...")
    result = engine.scan()
    print(f"\nSummary: {result.get('summary')}")
    print(f"Micro: {result.get('microstructure_stats')}")
    print("\nAll results:")
    for s in result.get("data", []):
        status = "BLOCKED" if s.get("risk_blocked") else s.get("signal")
        reason = s.get("risk_reason", "")
        print(f"  {s['symbol']}: {status:7s} score={s['score']:5.1f} conf={s['confidence']:2d}% regime={s.get('regime',''):8s} {reason}")
    engine.close()


if __name__ == "__main__":
    main()

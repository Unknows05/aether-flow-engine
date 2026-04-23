#!/usr/bin/env python3
"""Debug scan to see why signals are blocked."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import yaml
from src.engine_v2 import ScreeningEngineV2


def main():
    config = yaml.safe_load(open("config.yaml"))
    engine = ScreeningEngineV2(config, cache_dir="data")
    print("🔍 Running debug scan for 3 coins...")
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    for sym in symbols:
        result = engine.scan_single_symbol(sym)
        data = result.get("data", {})
        print(f"\n{sym}:")
        print(f"  signal={data.get('signal')} score={data.get('score')} conf={data.get('confidence')}")
        print(f"  regime={data.get('regime')} patterns={data.get('patterns_detected', [])}")
        print(f"  risk_blocked={data.get('risk_blocked')} risk_reason={data.get('risk_reason')}")
        print(f"  risk_check={data.get('risk_check')}")
        print(f"  session={data.get('session')}")
        print(f"  microstructure={data.get('microstructure')}")
    engine.close()


if __name__ == "__main__":
    main()

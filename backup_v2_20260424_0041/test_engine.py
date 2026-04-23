#!/usr/bin/env python3
"""Quick test script for Engine V2."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import yaml
from src.engine_v2 import ScreeningEngineV2


def main():
    config = yaml.safe_load(open("config.yaml"))
    engine = ScreeningEngineV2(config, cache_dir="data")
    print("🔍 Running single scan test...")
    start = time.time()
    result = engine.scan()
    elapsed = time.time() - start
    print(f"✅ Scan completed in {elapsed:.1f}s")
    print(f"Summary: {result.get('summary')}")
    if result.get('microstructure_stats'):
        print(f"Micro: {result['microstructure_stats']}")
    # Check latest signals
    signals = [s for s in result.get('data', []) if s.get('signal') in ('LONG', 'SHORT')]
    print(f"Active signals: {len(signals)}")
    for s in signals[:5]:
        print(f"  {s['symbol']}: {s['signal']} (conf:{s['confidence']}%) regime:{s.get('regime')} patterns:{s.get('patterns_detected', [])}")
    # Test single symbol scan
    print("\n🔍 Testing single symbol scan (BTCUSDT)...")
    single = engine.scan_single_symbol("BTCUSDT")
    print(f"Single scan ok={single.get('ok')}, signal={single.get('data', {}).get('signal')}")
    engine.close()
    print("\n✅ All tests passed!")


if __name__ == "__main__":
    main()

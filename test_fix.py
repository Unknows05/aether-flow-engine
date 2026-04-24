#!/usr/bin/env python3
"""
Test script untuk verifikasi fix signal generation.
Run: python3 test_fix.py
"""
import sys
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.signals import generate_signal

def test_signal_generation():
    """Test signal generation dengan berbagai score."""
    
    with open("config.yaml") as f:
        config = yaml.safe_load(f)
    
    print("="*60)
    print("🧪 TESTING SIGNAL GENERATION")
    print("="*60)
    print(f"\nConfig thresholds:")
    print(f"  long_min_score: {config['signal']['long_min_score']}")
    print(f"  short_min_score: {config['signal']['short_min_score']}")
    
    test_scores = [35, 40, 45, 50, 55, 60, 65]
    
    print(f"\n{'Score':<8} {'Signal':<8} {'Confidence':<12} {'Expected':<15}")
    print("-" * 60)
    
    for score in test_scores:
        coin_data = {
            "symbol": "TESTUSDT",
            "price": 100.0,
            "composite_score": score,
            "tf_metrics": {"15m": {"rsi": 50, "macd": 0, "vol_z": 0, "breakout_bull": False, "breakout_bear": False}},
            "tf_scores": {"15m": score},
            "regime": "SIDEWAYS",
            "klines": []
        }
        
        result = generate_signal(coin_data, config)
        
        expected = "WAIT"
        if score >= config['signal']['long_min_score']:
            expected = "LONG"
        elif score <= (100 - config['signal']['short_min_score']):
            expected = "SHORT"
            
        status = "✅" if result['signal'] == expected else "❌"
        print(f"{score:<8} {result['signal']:<8} {result['confidence']:<12} {expected:<15} {status}")
    
    print("\n" + "="*60)
    print("✅ Test complete!")
    print("="*60)

if __name__ == "__main__":
    test_signal_generation()

"""
Enhanced Market Data v2 — Real-time features with fallback.
Includes liquidation proxies, orderbook imbalance, funding anomalies.
"""
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

class EnhancedDataV2:
    """Enhanced data with fallback for missing endpoints."""
    
    def __init__(self, api=None, config=None):
        self.api = api
        self.config = config or {}
        logger.info("[EnhancedV2] Initialized")
    
    def get_candlestick_data(self, symbol: str, interval: str = "1m", limit: int = 1000) -> List[Dict]:
        """Get klines as proxy for real liquidation data."""
        try:
            # Use public klines as liquidation proxy
            df = self.api.get_klines(symbol, interval, limit)
            if df is None or len(df) == 0:
                return []
            # Calculate volume spike & spread widening
            df['volume_pct_change'] = df['volume'].pct_change()
            df['spread_pct'] = (df['high'] - df['low']) / df['close']
            volume_spike = df['volume_pct_change'] > 5.0  # 500% volume spike
            spread_widening = df['spread_pct'] > 0.02       # 2% spread
            return volume_spike | spread_widening
        except Exception as e:
            logger.debug(f"[EnhancedV2] Candlestick data error for {symbol}: {e}")
            return []
    
    def get_orderbook_imbalance(self, symbol: str, depth: int = 10) -> Optional[float]:
        """Estimate liquidation pressure from order book imbalance."""
        try:
            # Try public orderbook endpoint
            ob = self.api.get_orderbook(symbol, depth)
            if not ob or 'bids' not in ob or 'asks' not in ob:
                return None
            bids = [float(b[1]) for b in ob['bids'][:depth]]
            asks = [float(a[1]) for a in ob['asks'][:depth]]
            total_bid = sum(bids)
            total_ask = sum(asks)
            if total_bid + total_ask == 0:
                return 0.0
            return (total_bid - total_ask) / (total_bid + total_ask)  # -1 to 1
        except Exception as e:
            logger.debug(f"[EnhancedV2] Orderbook imbalance error for {symbol}: {e}")
            return None
    
    def get_funding_rate_anomaly(self, symbol: str) -> bool:
        """Detect funding rate anomalies indicating liquidation pressure."""
        try:
            funding = self.api.get_funding_rate(symbol)
            if not funding or len(funding) < 5:
                return False
            import pandas as pd
            df = pd.DataFrame(funding)
            z_score = (df['rate'] - df['rate'].rolling(20).mean()) / df['rate'].rolling(20).std()
            return z_score.abs().iloc[-1] > 2.0
        except Exception as e:
            logger.debug(f"[EnhancedV2] Funding anomaly error for {symbol}: {e}")
            return False

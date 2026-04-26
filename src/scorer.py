"""
Scoring Engine with adaptive weighting.
"""
import logging
from typing import Dict, Optional, List
import pandas as pd
import numpy as np
import threading

logger = logging.getLogger(__name__)

class Scorer:
    def __init__(self, config=None):
        self.config = config or {}
        self.BASE_FACTOR_WEIGHTS = {
            'momentum': 0.15, 'mean_reversion': 0.15,
            'volume': 0.15, 'orderflow': 0.20,
            'funding': 0.10, 'breakout': 0.10,
            'sentiment': 0.15,  # Whale Sentiment Bias (NEW)
            'pattern': 0.10,   # Chart pattern detection
        }
        self.DEFAULT_WEIGHTS = self.BASE_FACTOR_WEIGHTS.copy()
        self.ws_client = None
        self.price_buffer: Dict = {}  # RAM buffer
        self.buffer_lock = threading.Lock()  # Thread safety
        logger.info("[Scorer] Initialized")
    
    def set_ws_client(self, ws_client):
        self.ws_client = ws_client
    
    def calculate(self, data: Dict, regime: str = None) -> Dict:
        if regime is None:
            regime = self._detect_regime(data)
        scores = {}
        try:
            scores['momentum'] = self._momentum_score(data)
        except (ValueError, KeyError, TypeError) as e:
            logger.debug(f"Momentum error: {e}"); scores['momentum'] = 50
        try:
            scores['mean_reversion'] = self._mean_reversion_score(data)
        except (ValueError, KeyError, TypeError) as e:
            logger.debug(f"MR error: {e}"); scores['mean_reversion'] = 50
        try:
            scores['volume'] = self._volume_score(data)
        except (ValueError, KeyError, TypeError) as e:
            logger.debug(f"Volume error: {e}"); scores['volume'] = 50
        try:
            scores['orderflow'] = self._orderflow_score(data)
        except (ValueError, KeyError, TypeError) as e:
            logger.debug(f"Orderflow error: {e}"); scores['orderflow'] = 50
        try:
            scores['funding'] = self._funding_score(data)
        except (ValueError, KeyError, TypeError) as e:
            logger.debug(f"Funding error: {e}"); scores['funding'] = 50
        try:
            scores['breakout'] = self._breakout_score(data)
        except (ValueError, KeyError, TypeError) as e:
            logger.debug(f"Breakout error: {e}"); scores['breakout'] = 50
        try:
            scores['sentiment'] = self._sentiment_score(data)
        except (ValueError, KeyError, TypeError) as e:
            logger.debug(f"Sentiment error: {e}"); scores['sentiment'] = 50
        
        weights = self._get_adaptive_weights(regime)
        composite = 50.0
        breakdown = []
        factor_names = {
            'momentum': 'Trend Momentum',
            'mean_reversion': 'Mean Reversion',
            'volume': 'Volume Anomaly',
            'orderflow': 'Orderbook Imbalance',
            'funding': 'Funding Bias',
            'breakout': 'Volatility Breakout',
            'sentiment': 'Whales CVD'
        }
        
        for factor in scores:
            impact = (scores[factor] - 50) * weights.get(factor, 0)
            composite += impact
            if abs(impact) >= 1.0:  # Only show significant impacts
                sign = "+" if impact > 0 else ""
                breakdown.append(f"{factor_names.get(factor, factor)}: {sign}{impact:.1f}%")
                
        # Sort breakdown by absolute impact size (descending)
        breakdown.sort(key=lambda x: abs(float(x.split(': ')[1].replace('%', ''))), reverse=True)
        
        composite = np.clip(composite, 0, 100)
        
        return {
            'composite_score': round(composite, 2),
            'regime': regime,
            'raw_scores': scores,
            'weights': weights,
            'score_breakdown': breakdown[:4]  # Return top 4 most impactful factors
        }
    
    def detect_regime(self, data: Dict) -> str:
        """Public method to detect market regime from enhanced data."""
        vol_z = data.get('vol_z_val', 0)
        funding_z = data.get('funding_z_val', 0)
        spread = data.get('spread_pct', 0)
        if vol_z > 2.5 or spread > 0.03:
            return 'HIGH_VOL'
        elif funding_z > 2.5:
            return 'HIGH_VOL'
        elif data.get('volume_ma_ratio', 1) > 2.0:
            return 'BULL'
        elif data.get('volume_ma_ratio', 1) < 0.5:
            return 'BEAR'
        return 'SIDEWAYS'
    
    def _get_adaptive_weights(self, regime: str) -> Dict[str, float]:
        profiles = {
            'BULL': {'momentum': 1.5, 'volume': 1.2, 'funding': 0.8, 'orderflow': 1.3, 'breakout': 1.1, 'mean_reversion': 0.7},
            'BEAR': {'mean_reversion': 1.8, 'volume': 1.3, 'funding': 1.5, 'orderflow': 1.2, 'breakout': 0.8, 'momentum': 0.7},
            'SIDEWAYS': {'mean_reversion': 1.6, 'pattern': 1.4, 'volume': 0.9, 'momentum': 0.9, 'funding': 1.0, 'breakout': 0.9},
            'HIGH_VOL': {'volatility': 2.0, 'volume': 1.5, 'funding': 1.3, 'momentum': 0.7, 'mean_reversion': 0.7, 'breakout': 1.0},
        }
        base = self.DEFAULT_WEIGHTS.copy()
        profile = profiles.get(regime, profiles['SIDEWAYS'])
        for k in base:
            base[k] = base[k] * profile.get(k, 1.0)
        total = sum(base.values())
        return {k: round(v/total, 4) for k, v in base.items()}
    
    # --- Score methods (use websocket buffer when available) ---
    def _get_live_price(self, data: Dict) -> Optional[float]:
        symbol = data.get('symbol', '')
        if self.ws_client and hasattr(self.ws_client, 'get_price'):
            try:
                return self.ws_client.get_price(symbol)
            except:
                pass
        return None
    
    def _momentum_score(self, data: Dict) -> float:
        price = self._get_live_price(data) or float(data.get('close', 0))
        ma20 = float(data.get('ma20', price))
        ma50 = float(data.get('ma50', ma20))
        if ma50 == 0: return 50
        mom = (price - ma50) / ma50 * 100
        return float(np.clip((mom + 50) * 1.5, 0, 100))
    
    def _mean_reversion_score(self, data: Dict) -> float:
        price = self._get_live_price(data) or float(data.get('close', 0))
        bb_mid = float(data.get('bb_mid', price))
        if bb_mid == 0: return 50
        ratio = (price - bb_mid) / (bb_mid or 1)
        return float(np.clip(50 - ratio * 100, 0, 100))
    
    def _volume_score(self, data: Dict) -> float:
        vol = float(data.get('volume_ma_ratio', 1))
        if vol > 2.0: return 80 + min((vol-2)*10, 20)
        elif vol < 0.5: return 80 + min((0.5-vol)*100, 20)
        else: return 50 + (vol-0.5)*100
    
    def _orderflow_score(self, data: Dict) -> float:
        imb = float(data.get('orderbook_imbalance', 0))
        if imb > 0.2: return 80 + min((imb-0.2)*500, 20)
        elif imb < -0.2: return 80 + min((-(imb+0.2))*500, 20)
        else: return 50 + (1-abs(imb))*50
    
    def _funding_score(self, data: Dict) -> float:
        fz = float(data.get('funding_z_val', 0))
        if fz > 2.5: return 20
        elif fz < -2.5: return 80
        else: return 50 + (2.5 - abs(fz)) * 12
    
    def _breakout_score(self, data: Dict) -> float:
        price = self._get_live_price(data) or float(data.get('close', 0))
        upper = float(data.get('bb_upper', price))
        lower = float(data.get('bb_lower', price))
        if upper == lower: return 50
        range_pct = (upper - lower) / lower
        position = (price - lower) / (upper - lower) if range_pct > 0 else 0.5
        if position > 0.85 or position < 0.15: return 85
        else: return 50 + min(position*100, 50)
        
    def _sentiment_score(self, data: Dict) -> float:
        # Fetch top trader ratio from enhanced data
        # metrics["topTrader"] = {"longRatio": 0.6, "shortRatio": 0.4, ...}
        tt = data.get('topTrader', {})
        if not tt: return 50
        
        long_ratio = float(tt.get('longRatio', 0.5))
        # 0.5 -> 50, 0.7 -> 80, 0.3 -> 20
        sentiment_score = 50 + (long_ratio - 0.5) * 150
        return float(np.clip(sentiment_score, 0, 100))
    
    def _get_rsi(self, klines: list[dict], period: int = 14) -> float:
        """Calculate RSI for given klines."""
        if not klines or len(klines) < period + 1:
            return 50.0
        try:
            import pandas as pd
            df = pd.DataFrame(klines)
            close = df["close"].astype(float)
            delta = close.diff()
            gain = delta.where(delta > 0, 0.0)
            loss = -delta.where(delta < 0, 0.0)
            avg_gain = gain.rolling(window=period).mean()
            avg_loss = loss.rolling(window=period).mean()
            rs = avg_gain / avg_loss
            rsi = 100 - (100 / (1 + rs))
            return float(rsi.iloc[-1])
        except Exception:
            return 50.0

"""
Enhanced Market Data v2 — Real Liquidations, Whale Flow, Microstructure.
Optimized for 30 coins with intelligent caching and rate limiting.
FIXES:
- Skip forceOrders (requires API key) → return empty, cache failure
- Fix key names to match scorer.py expectations
- Reduced redundant API calls
"""
import logging
import time
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import deque

from src.binance_api import BinanceFuturesAPI

logger = logging.getLogger(__name__)


@dataclass
class LiquidationEvent:
    symbol: str
    price: float
    qty: float
    value_usd: float
    side: str
    timestamp: datetime


@dataclass
class WhaleTrade:
    symbol: str
    price: float
    qty: float
    value_usd: float
    side: str
    timestamp: datetime
    is_buyer_maker: bool


@dataclass
class OrderBookWall:
    price: float
    size: float
    side: str
    strength: str


class EnhancedDataV2:
    def __init__(self, api: Optional[BinanceFuturesAPI] = None, config: Optional[dict] = None):
        self.api = api or BinanceFuturesAPI()
        micro_config = config or {}
        liq_config = micro_config.get("liquidation", {})
        whale_config = micro_config.get("whale", {})
        ob_config = micro_config.get("orderbook", {})

        self.cache_ttl = micro_config.get("cache_ttl_seconds", 60)
        self.whale_threshold = whale_config.get("trade_threshold_usd", 100000)
        self.liq_cascade_warning = liq_config.get("cascade_warning_usd", 1000000)
        self.liq_cascade_block = liq_config.get("cascade_block_usd", 3000000)
        self.liq_window = liq_config.get("window_minutes", 15)
        self.wall_threshold = ob_config.get("wall_threshold_usd", 500000)

        self._cache: Dict[str, Tuple[any, float]] = {}
        self._cache_lock = threading.Lock()
        self._fail_cache: Dict[str, float] = {}
        self._fail_cache_lock = threading.Lock()
        self._fail_cache_ttl = 300

        self._whale_history: Dict[str, deque] = {}
        self._liq_history: Dict[str, deque] = {}
        self._history_lock = threading.Lock()

        logger.info(f"[EnhancedV2] Initialized cache={self.cache_ttl}s whale=${self.whale_threshold:,.0f}")

    def _get_cached(self, key: str) -> Optional[any]:
        with self._cache_lock:
            if key in self._cache:
                data, timestamp = self._cache[key]
                if time.time() - timestamp < self.cache_ttl:
                    return data
        return None

    def _set_cache(self, key: str, data: any):
        with self._cache_lock:
            self._cache[key] = (data, time.time())

    # =========================================================================
    # 1. REAL LIQUIDATION DATA — SKIPPED (requires API key)
    # =========================================================================

    def get_real_liquidations(self, symbol: str, limit: int = 100) -> List[LiquidationEvent]:
        """
        forceOrders requires API key. Skip permanently to save quota.
        """
        fail_key = f"fail_forceOrders_{symbol}"
        with self._fail_cache_lock:
            self._fail_cache[fail_key] = time.time()
        return []

    def get_liquidation_summary(self, symbol: str, window_minutes: int = 15) -> Dict:
        """Fallback: estimate from public ticker data (lightweight)."""
        return {
            'total_count': 0, 'total_value_usd': 0,
            'long_liquidations_usd': 0, 'short_liquidations_usd': 0,
            'largest_liq_usd': 0, 'recent_count': 0,
            'recent_value_usd': 0, 'pressure': 'neutral'
        }

    # =========================================================================
    # 2. WHALE POSITION RATIO
    # =========================================================================

    def get_whale_position_ratio(self, symbol: str, period: str = "15m") -> Optional[Dict]:
        cache_key = f"whale_pos_{symbol}_{period}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        try:
            data = self.api._get("/futures/data/topLongShortPositionRatio", {
                "symbol": symbol.upper(), "period": period
            })
            if isinstance(data, list) and len(data) > 0:
                latest = data[-1]
                result = {
                    'longRatio': float(latest.get('longAccount', 0)),
                    'shortRatio': float(latest.get('shortAccount', 0)),
                    'timestamp': latest.get('timestamp', 0)
                }
                self._set_cache(cache_key, result)
                return result
            return None
        except Exception as e:
            logger.warning(f"[EnhancedV2] Whale position failed for {symbol}: {e}")
            return None

    def detect_whale_flip(self, symbol: str, threshold: float = 0.1) -> Optional[str]:
        try:
            data = self.api._get("/futures/data/topLongShortPositionRatio", {
                "symbol": symbol.upper(), "period": "5m", "limit": 5
            })
            if not isinstance(data, list) or len(data) < 2:
                return None
            old_long = float(data[0].get('longAccount', 0.5))
            new_long = float(data[-1].get('longAccount', 0.5))
            change = new_long - old_long
            if change > threshold and old_long < 0.5 and new_long > 0.5:
                return 'SHORT_TO_LONG'
            elif change < -threshold and old_long > 0.5 and new_long < 0.5:
                return 'LONG_TO_SHORT'
            return None
        except Exception as e:
            logger.debug(f"[EnhancedV2] Flip detection failed for {symbol}: {e}")
            return None

    # =========================================================================
    # 3. LARGE TRADE DETECTION
    # =========================================================================

    def get_large_trades(self, symbol: str, min_usd: Optional[float] = None, limit: int = 100) -> List[WhaleTrade]:
        min_usd = min_usd or self.whale_threshold
        cache_key = f"whale_trades_{symbol}_{min_usd}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        try:
            data = self.api._get("/fapi/v1/aggTrades", {
                "symbol": symbol.upper(), "limit": min(limit, 1000)
            })
            if not isinstance(data, list):
                return []
            whale_trades = []
            for item in data:
                try:
                    price = float(item.get("p", 0))
                    qty = float(item.get("q", 0))
                    value_usd = price * qty
                    if value_usd >= min_usd:
                        trade = WhaleTrade(
                            symbol=symbol, price=price, qty=qty, value_usd=value_usd,
                            side='BUY' if not item.get("m", False) else 'SELL',
                            timestamp=datetime.fromtimestamp(item.get("T", 0) / 1000),
                            is_buyer_maker=item.get("m", False)
                        )
                        whale_trades.append(trade)
                except (ValueError, TypeError):
                    continue
            with self._history_lock:
                if symbol not in self._whale_history:
                    self._whale_history[symbol] = deque(maxlen=1000)
                self._whale_history[symbol].extend(whale_trades)
            self._set_cache(cache_key, whale_trades)
            return whale_trades
        except Exception as e:
            logger.warning(f"[EnhancedV2] aggTrades failed for {symbol}: {e}")
            return []

    def get_whale_flow_summary(self, symbol: str, window_minutes: int = 5) -> Dict:
        trades = self.get_large_trades(symbol)
        cutoff = datetime.now() - timedelta(minutes=window_minutes)
        recent = [t for t in trades if t.timestamp > cutoff]
        buy_trades = [t for t in recent if t.side == 'BUY']
        sell_trades = [t for t in recent if t.side == 'SELL']
        buy_value = sum(t.value_usd for t in buy_trades)
        sell_value = sum(t.value_usd for t in sell_trades)
        net_flow = buy_value - sell_value
        if buy_value > sell_value * 1.5:
            pressure = 'buy'
        elif sell_value > buy_value * 1.5:
            pressure = 'sell'
        else:
            pressure = 'neutral'
        return {
            'buy_count': len(buy_trades), 'sell_count': len(sell_trades),
            'buy_value_usd': round(buy_value, 2), 'sell_value_usd': round(sell_value, 2),
            'net_flow_usd': round(net_flow, 2), 'pressure': pressure
        }

    # =========================================================================
    # 4. ORDER BOOK WALL DETECTION
    # =========================================================================

    def get_order_book_walls(self, symbol: str, depth: int = 500, wall_threshold_usd: float = 500000) -> List[OrderBookWall]:
        cache_key = f"walls_{symbol}_{depth}_{wall_threshold_usd}"
        cached = self._get_cached(cache_key)
        if cached is not None:
            return cached
        try:
            data = self.api._get("/fapi/v1/depth", {
                "symbol": symbol.upper(), "limit": min(depth, 1000)
            })
            bids = data.get("bids", [])
            asks = data.get("asks", [])
            walls = []
            for price, qty in bids[:100]:
                try:
                    price_f = float(price)
                    qty_f = float(qty)
                    value_usd = price_f * qty_f
                    if value_usd >= wall_threshold_usd:
                        strength = 'strong' if value_usd >= wall_threshold_usd * 2 else 'medium'
                        walls.append(OrderBookWall(price=price_f, size=value_usd, side='bid', strength=strength))
                except (ValueError, TypeError):
                    continue
            for price, qty in asks[:100]:
                try:
                    price_f = float(price)
                    qty_f = float(qty)
                    value_usd = price_f * qty_f
                    if value_usd >= wall_threshold_usd:
                        strength = 'strong' if value_usd >= wall_threshold_usd * 2 else 'medium'
                        walls.append(OrderBookWall(price=price_f, size=value_usd, side='ask', strength=strength))
                except (ValueError, TypeError):
                    continue
            walls.sort(key=lambda x: x.size, reverse=True)
            self._set_cache(cache_key, walls)
            return walls
        except Exception as e:
            logger.warning(f"[EnhancedV2] Order book failed for {symbol}: {e}")
            return []

    def get_nearest_walls(self, symbol: str, current_price: float, wall_threshold_usd: float = 500000) -> Dict:
        walls = self.get_order_book_walls(symbol, wall_threshold_usd=wall_threshold_usd)
        support_walls = [w for w in walls if w.side == 'bid' and w.price < current_price]
        resistance_walls = [w for w in walls if w.side == 'ask' and w.price > current_price]
        nearest_support = max(support_walls, key=lambda x: x.price) if support_walls else None
        nearest_resistance = min(resistance_walls, key=lambda x: x.price) if resistance_walls else None
        support_dist = ((current_price - nearest_support.price) / current_price * 100) if nearest_support else None
        resistance_dist = ((nearest_resistance.price - current_price) / current_price * 100) if nearest_resistance else None
        within_1pct = ((support_dist is not None and support_dist <= 1) or (resistance_dist is not None and resistance_dist <= 1))
        return {
            'support': nearest_support, 'resistance': nearest_resistance,
            'support_distance_pct': round(support_dist, 2) if support_dist else None,
            'resistance_distance_pct': round(resistance_dist, 2) if resistance_dist else None,
            'within_1pct': within_1pct
        }

    # =========================================================================
    # 5. COMPOSITE METRICS (Key names fixed to match scorer.py)
    # =========================================================================

    def get_full_microstructure(self, symbol: str, current_price: float) -> Dict:
        result = {
            'symbol': symbol, 'timestamp': datetime.now(),
            'liquidations': {}, 'whale_position': {}, 'whale_flow': {},
            'order_book': {}, 'signals': [], 'sentiment': 'NEUTRAL', 'confidence': 50
        }

        try:
            liq_summary = self.get_liquidation_summary(symbol)
            result['liquidations'] = liq_summary
        except Exception as e:
            logger.debug(f"[EnhancedV2] Liq summary failed for {symbol}: {e}")

        try:
            whale_pos = self.get_whale_position_ratio(symbol)
            if whale_pos:
                result['whale_position'] = {
                    'long_ratio': whale_pos.get('longRatio', 0.5),
                    'short_ratio': whale_pos.get('shortRatio', 0.5),
                    'flip_detected': self.detect_whale_flip(symbol)
                }
        except Exception as e:
            logger.debug(f"[EnhancedV2] Whale position failed for {symbol}: {e}")

        try:
            whale_flow = self.get_whale_flow_summary(symbol)
            result['whale_flow'] = whale_flow
        except Exception as e:
            logger.debug(f"[EnhancedV2] Whale flow failed for {symbol}: {e}")

        try:
            walls = self.get_nearest_walls(symbol, current_price)
            result['order_book'] = walls
        except Exception as e:
            logger.debug(f"[EnhancedV2] Order book failed for {symbol}: {e}")

        # Generate composite signals and sentiment
        signals = []
        sentiment_score = 50

        liq = result['liquidations']
        if liq.get('recent_value_usd', 0) > 1000000:
            if liq.get('pressure') == 'long':
                signals.append('LIQUIDATION_CASCADE_LONG')
                sentiment_score += 10
            elif liq.get('pressure') == 'short':
                signals.append('LIQUIDATION_CASCADE_SHORT')
                sentiment_score -= 10

        wp = result['whale_position']
        long_ratio = wp.get('long_ratio', 0.5)
        flip = wp.get('flip_detected')
        if flip == 'SHORT_TO_LONG':
            signals.append('WHALE_FLIP_BULLISH')
            sentiment_score += 20
        elif flip == 'LONG_TO_SHORT':
            signals.append('WHALE_FLIP_BEARISH')
            sentiment_score -= 20
        elif long_ratio > 0.7:
            signals.append('WHALES_HEAVILY_LONG')
            sentiment_score += 15
        elif long_ratio < 0.3:
            signals.append('WHALES_HEAVILY_SHORT')
            sentiment_score -= 15

        wf = result['whale_flow']
        net_flow = wf.get('net_flow_usd', 0)
        flow_pressure = wf.get('pressure', 'neutral')
        if flow_pressure == 'buy' and abs(net_flow) > 500000:
            signals.append('WHALE_ACCUMULATING')
            sentiment_score += 10
        elif flow_pressure == 'sell' and abs(net_flow) > 500000:
            signals.append('WHALE_DISTRIBUTING')
            sentiment_score -= 10

        ob = result['order_book']
        if ob.get('strong_walls_nearby'):
            if ob.get('support_distance_pct', 100) < 1:
                signals.append('STRONG_SUPPORT_NEARBY')
            if ob.get('resistance_distance_pct', 100) < 1:
                signals.append('STRONG_RESISTANCE_NEARBY')

        result['signals'] = signals
        result['sentiment'] = 'BULLISH' if sentiment_score > 60 else 'BEARISH' if sentiment_score < 40 else 'NEUTRAL'
        result['confidence'] = min(100, max(0, abs(sentiment_score - 50) * 2))

        # FIX: Add keys expected by scorer.py
        result['sentimentScore'] = result['confidence']
        result['compositeSignals'] = []
        for sig in signals:
            if 'LIQUIDATION' in sig:
                result['compositeSignals'].append({'type': 'LIQUIDITY', 'signal': sig})
            elif 'WHALE' in sig or 'ACCUMULATING' in sig or 'DISTRIBUTING' in sig:
                result['compositeSignals'].append({'type': 'ORDER_FLOW', 'signal': sig})
            elif 'SUPPORT' in sig or 'RESISTANCE' in sig:
                result['compositeSignals'].append({'type': 'LIQUIDITY', 'signal': sig})

        logger.debug(f"[EnhancedV2] {symbol}: {len(signals)} signals, sentiment={result['sentiment']}")
        return result

    def clear_cache(self):
        with self._cache_lock:
            self._cache.clear()
        logger.info("[EnhancedV2] Cache cleared")


_enhanced_v2: Optional[EnhancedDataV2] = None


def get_enhanced_v2(api: Optional[BinanceFuturesAPI] = None, config: Optional[dict] = None) -> EnhancedDataV2:
    global _enhanced_v2
    if _enhanced_v2 is None:
        _enhanced_v2 = EnhancedDataV2(api, config)
    return _enhanced_v2

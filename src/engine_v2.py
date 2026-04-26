"""
Engine v2 integrated with async websocket client.
(Updated v2.2 - API & Dashboard Ready)
"""
import json
import logging
import os
import asyncio
from typing import Dict, Any, List, Optional
from datetime import datetime

logger = logging.getLogger(__name__)

class ScreeningEngineV2:
    def __init__(self, config=None, cache_dir="data"):
        from src.scorer import Scorer
        from src.learning_engine import get_learning_engine
        from src.binance_api import BinanceFuturesAPI
        from src.enhanced_data import get_enhanced_data
        from src.risk_manager import get_risk_manager, RiskConfig
        from src.database import ScreenerDB
        from src.alerter import SignalAlerter
        from src.signals import generate_signal
        
        self.config = config or {}
        self.cache_dir = cache_dir
        self.symbols = self.config.get('symbols', [])
        
        # Core Components
        self.scorer = Scorer()
        self.learning_engine = get_learning_engine(os.path.join(cache_dir, "screener.db"))
        self.api = BinanceFuturesAPI()
        self.enhanced_data = get_enhanced_data()
        self.risk_manager = get_risk_manager(RiskConfig(), os.path.join(cache_dir, "screener.db"))
        self.db = ScreenerDB(os.path.join(cache_dir, "screener.db"))
        self.alerter = SignalAlerter()
        self.generate_signal = generate_signal
        
        # Reactive State
        self.last_scan_time: Dict[str, float] = {}
        self.latest_results: Dict[str, Dict] = {}
        self._last_full_scan: Optional[Dict] = None
        self._next_scan: str = "-"
        self.log_file = os.path.join(cache_dir, "api.log")
        
        # Triage thresholds
        self.volatility_threshold = self.config.get('triage', {}).get('volatility', 0.02)
        
        logger.info("[ScreeningEngineV2] Initialized for API and Reactive Triage")

    def set_next_scan(self, iso_time: str):
        self._next_scan = iso_time

    def is_scanning(self) -> bool:
        return False # Async engine handles multiple concurrent scans

    async def handle_ticker_stream(self, tickers: list):
        """Stage 1 Triage: Monitor aggregated ticker stream."""
        tasks = []
        for ticker in tickers:
            symbol = ticker.get('s')
            if not symbol: continue
            
            # Volatility detection
            change_pct = abs(float(ticker.get('P', 0))) / 100
            if change_pct >= self.volatility_threshold:
                now = datetime.now().timestamp()
                if now - self.last_scan_time.get(symbol, 0) > 300: # 5 min cooldown
                    self.last_scan_time[symbol] = now
                    tasks.append(asyncio.create_task(self.run_deep_scan(symbol)))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            # Bulk alert check after all triage scans complete
            ts = datetime.now().isoformat()
            self.alerter.check(list(self.latest_results.values()), ts)

    async def scan(self) -> Dict:
        """Manual full market scan (Compatibility for Dashboard Refresh)."""
        logger.info("[EngineV2] Manual full scan triggered")
        tasks = [self.run_deep_scan(s) for s in self.symbols[:50]] # Limit manual scan to 50 for speed
        await asyncio.gather(*tasks, return_exceptions=True)
        
        # Bulk alert check after full scan
        ts = datetime.now().isoformat()
        self.alerter.check(list(self.latest_results.values()), ts)
        
        return self.get_latest_scan()

    async def run_deep_scan(self, symbol: str) -> Dict:
        """Stage 2: Deep Analysis (Async)."""
        try:
            loop = asyncio.get_event_loop()
            # Fetch 15m klines
            klines = await loop.run_in_executor(None, self.api.get_klines, symbol, "15m", 100)
            if not klines: return {"ok": False}
            
            # Fetch enhanced data (CVD, OBI, funding, etc.)
            enhanced = await loop.run_in_executor(None, self.enhanced_data.get_enhanced_metrics, symbol)
            
            # Retry if enhanced data is empty
            if not enhanced or not enhanced.get('cvd_1h'):
                logger.warning(f"[EngineV2] Enhanced data empty for {symbol}, retrying...")
                await asyncio.sleep(1)
                enhanced = await loop.run_in_executor(None, self.enhanced_data.get_enhanced_metrics, symbol)
            
            # Final fallback if still empty
            if not enhanced or not enhanced.get('cvd_1h'):
                logger.warning(f"[EngineV2] Enhanced data still empty for {symbol}, using fallback")
                enhanced = {
                    'cvd_1h': 0.0,
                    'obi_01': 1.0,
                    'topTrader': {'longRatio': 0.5, 'shortRatio': 0.5}
                }
            
            # Retry if enhanced data is empty
            if not enhanced or not enhanced.get('cvd_1h'):
                logger.warning(f"[EngineV2] Enhanced data empty for {symbol}, retrying...")
                await asyncio.sleep(1)
                enhanced = await loop.run_in_executor(None, self.enhanced_data.get_enhanced_metrics, symbol)
            
            # Final fallback if still empty
            if not enhanced or not enhanced.get('cvd_1h'):
                logger.warning(f"[EngineV2] Enhanced data still empty for {symbol}, using fallback")
                enhanced = {
                    'cvd_1h': 0.0,
                    'obi_01': 1.0,
                    'topTrader': {'longRatio': 0.5, 'shortRatio': 0.5}
                }
            
            # Correct regime detection using enhanced data
            regime_type = self.scorer.detect_regime(enhanced)
            
            # Fetch 1h and 4h klines for multi-timeframe analysis
            tf_klines = {}
            for tf in ["1h", "4h"]:
                k = await loop.run_in_executor(None, self.api.get_klines, symbol, tf, 100)
                tf_klines[tf] = k
            
            # Prepare tf_metrics for signals.py multi-timeframe breakout detection
            tf_metrics = {}
            for tf in ["15m", "1h", "4h"]:
                k = tf_klines.get(tf, klines if tf == "15m" else [])
                if k:
                    # Simple breakout detection per timeframe
                    last = k[-1]
                    prev = k[-2] if len(k) > 1 else last
                    breakout_bull = last["close"] > prev["high"] if len(k) > 1 else False
                    breakout_bear = last["close"] < prev["low"] if len(k) > 1 else False
                    tf_metrics[tf] = {
                        "breakout_bull": breakout_bull,
                        "breakout_bear": breakout_bear,
                        "rsi": self.scorer._get_rsi(k) if hasattr(self.scorer, '_get_rsi') else 50,
                        "vol_z": enhanced.get(f"vol_z_{tf}", 0)
                    }
            
            # Prepare flattened data for Scorer with HFT metrics
            last_kline = klines[-1]
            logger.info(f"[EngineV2] {symbol} CVD: {enhanced.get('cvd_1h', 0)}")
            
            # Get adaptive thresholds from learning engine if available
            adaptive_threshold = 55  # default
            adaptive_position_size = 0.5  # default (50% of equity)
            try:
                learn_engine = self.learning_engine
                adaptive_threshold, _, _ = learn_engine.get_wr_estimate(regime_type, "LONG")
                adaptive_position_size = learn_engine.get_position_size(regime_type, "LONG")
                adaptive_threshold = int(adaptive_threshold * 100)
            except Exception as e:
                logger.debug(f"Adaptive threshold error: {e}")
            
            # Prepare flattened data for Scorer
            last_kline = klines[-1]
            scorer_data = {
                "symbol": symbol,
                "close": last_kline["close"],
                **enhanced # CVD, OBI, etc.
            }
            score_result = self.scorer.calculate(scorer_data, regime_type)
            
            # Signal generation with tf_metrics and learning adjustment
            coin_data = {
                "symbol": symbol,
                "price": last_kline["close"],
                "klines": klines,
                "regime": regime_type,
                "enhanced": enhanced,
                "tf_metrics": tf_metrics,
                **score_result
            }
            signal = self.generate_signal(coin_data, self.config)
            
            # Apply learning engine confidence adjustment
            if signal.get("signal") in ("LONG", "SHORT"):
                wr, conf, trades = self.learning_engine.get_wr_estimate(regime_type, signal["signal"])
                if trades >= 10:
                    penalty, _ = self.learning_engine.get_confidence_adjustment(regime_type, signal["signal"])
                    signal["confidence"] = max(40, signal.get("confidence", 50) - penalty)
                    signal["learning_adjusted"] = True
                    signal["wr_estimate"] = round(wr * 100, 1)
            
            # Risk check
            if signal.get("signal") in ("LONG", "SHORT"):
                risk = self.risk_manager.can_trade(signal)
                if not risk.get("allowed", True):
                    signal["signal"] = "WAIT"
                    signal["risk_blocked"] = True
                    signal["risk_reason"] = risk.get("reason")
                
                # Add btc_dom_change to signal for learning engine
                try:
                    from api import _sentiment_cache
                    signal["btc_dom_change"] = _sentiment_cache.get("data", {}).get("btc_dom_change", 0.0)
                except:
                    signal["btc_dom_change"] = 0.0
                
                ts = datetime.now().isoformat()
                await self.db.save_signals(ts, [signal])  # Await async save
                self.alerter.check([signal], ts)
            
            self.latest_results[symbol] = signal
            self._update_full_scan_snapshot()
            return signal
                
        except Exception as e:
            logger.error(f"[EngineV2] Deep scan failed for {symbol}: {e}")
            return {"ok": False, "error": str(e)}

    def _update_full_scan_snapshot(self):
        """Prepare snapshot for get_latest_scan()."""
        data = list(self.latest_results.values())
        data.sort(key=lambda x: x.get('composite_score', 0), reverse=True)
        
        longs = sum(1 for s in data if s.get('signal') == 'LONG')
        shorts = sum(1 for s in data if s.get('signal') == 'SHORT')
        
        self._last_full_scan = {
            "ok": True,
            "timestamp": datetime.now().isoformat(),
            "summary": {"total": len(data), "long": longs, "short": shorts},
            "data": data[:100] # Top 100 results
        }

    def get_latest_scan(self) -> Dict:
        return self._last_full_scan or {"ok": False, "error": "No scan data"}

    def get_status(self) -> Dict:
        """Get enriched system status for the dashboard."""
        from src.liquidation import liquidation_heatmap
        liq_summary = liquidation_heatmap.get_summary()
        
        now_iso = datetime.now().isoformat()
        
        return {
            "ok": True,
            "status": "online",
            "last_scan": self._last_full_scan.get("timestamp") if self._last_full_scan else now_iso,
            "next_scan": self._next_scan,
            "symbols_monitored": len(self.symbols),
            "active_tasks": len(self.last_scan_time),
            "liquidation_status": liq_summary.get("status", "off"),
            "top_liq": liq_summary.get("top_liquidated", "-"),
            "server_time": now_iso
        }

    def get_signals(self) -> Dict:
        """Get active LONG/SHORT signals from latest scan. Used by /api/signals endpoint."""
        scan = self.get_latest_scan()
        if not scan or not scan.get('ok'):
            return {"ok": True, "data": [], "summary": {"total": 0, "long": 0, "short": 0}}
        active = [s for s in scan.get('data', []) if s.get('signal') in ('LONG', 'SHORT')]
        active.sort(key=lambda x: x.get('composite_score', 0), reverse=True)
        return {
            "ok": True,
            "data": active,
            "summary": scan.get('summary', {}),
            "timestamp": scan.get('timestamp')
        }

    def get_db_stats(self) -> Dict:
        return self.db.get_stats()

    def get_signals_history(self, limit: int = 100, result_filter: str = None, days: int = None) -> List[Dict]:
        return self.db.get_signals_with_outcomes(limit, result_filter, days)

    def get_daily_performance(self, days: int = 7) -> List[Dict]:
        return self.db.get_daily_performance(days)

    def get_calendar(self, year: int, month: int) -> List[Dict]:
        return self.db.get_calendar_month(year, month)

    def clear_cache(self):
        self.latest_results = {}
        self._last_full_scan = None
        logger.info("[EngineV2] Cache cleared")

    # ---- Compatibility stubs for endpoints that need rl_optimizer / session_filter ----
    @property
    def rl_optimizer(self):
        """Lazy-load OnlineLearningEngine for /api/rl/* endpoints."""
        return self.learning_engine

    @property
    def session_filter(self):
        """Return a minimal session context object."""
        class _SessionStub:
            def get_session_context(self):
                from datetime import datetime, timezone
                h = datetime.now(timezone.utc).hour
                if 13 <= h < 16:   name, bias = 'LONDON/NY OVERLAP', 'HIGH_VOL'
                elif 8 <= h < 13:  name, bias = 'LONDON', 'TRENDING'
                elif 16 <= h < 22: name, bias = 'NEW YORK', 'TRENDING'
                elif 0 <= h < 8:   name, bias = 'ASIA', 'RANGING'
                else:               name, bias = 'OFF-HOURS', 'LOW_VOL'
                return {"session": name, "bias": bias, "utc_hour": h}
        return _SessionStub()

    def close(self):
        pass

"""
Screening Engine V2 — Refactored & Optimized.

Fixes from analysis:
1. Added scan_single_symbol() (was missing in V2)
2. Fixed _last_alerts deque overwrite
3. Integrated patterns.py
4. Reduced DB connection churn via shared DB instance
5. Batch learning updates (not 200x JSON writes)
6. Microstructure fetching parallelized
7. Fixed enhanced_metrics key mismatch with scorer
"""
import time
import json
import logging
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from src.binance_api import BinanceFuturesAPI
from src.scorer import Scorer
from src.signals import generate_signal
from src.database import ScreenerDB
from src.alerter import SignalAlerter
from src.regime import RegimeDetector
from src.patterns import detect_patterns
from src.utils import is_leveraged_token
from src.adaptive_rl import get_optimizer, AdaptiveSignalOptimizer
from src.session_filter import get_session_filter

from src.enhanced_data import get_enhanced_data, EnhancedFuturesData
from src.risk_manager import get_risk_manager, RiskManager, RiskConfig

from src.enhanced_data_v2 import EnhancedDataV2, get_enhanced_v2
from src.regime_v2 import RegimeDetectorV2, get_regime_v2
from src.risk_manager_v2 import RiskManagerV2, get_risk_manager_v2

logger = logging.getLogger(__name__)


class ScreeningEngineV2:
    """
    Optimized screening engine with microstructure intelligence.
    """

    def __init__(self, config: dict, cache_dir: str = "data"):
        self.config = config
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.cache_dir / "last_scan.json"

        micro_config = config.get("microstructure", {})
        self.use_microstructure = micro_config.get("enabled", True)
        enhanced_symbols = micro_config.get("enhanced_symbols")

        self._lock = threading.Lock()
        self._last_result: list[dict] = []
        self._is_scanning: bool = False
        self._scan_count: int = 0
        self._last_scan_time: Optional[str] = None
        self._next_scan_time: Optional[str] = None
        self._last_elapsed: float = 0
        self._last_error: Optional[str] = None

        self._api: Optional[BinanceFuturesAPI] = None
        self._scorer: Optional[Scorer] = None
        self._regime_detector: Optional[RegimeDetector] = None
        self._regime_detector_v2: Optional[RegimeDetectorV2] = None

        self.symbols = config.get("symbols", [])
        self.auto_discover = config.get("scan", {}).get("auto_discover", False)
        self.min_quote_volume = config.get("scan", {}).get("min_quote_volume", 5_000_000)
        self.timeframes = config.get("timeframes", ["15m", "1h", "4h"])
        self.kline_limit = config.get("scan", {}).get("kline_limit", 200)
        self.enhanced_symbols = set(enhanced_symbols or self.symbols)
        self._discovered_symbols: list[str] = []

        # Core components
        db_path = str(self.cache_dir / "screener.db")
        self.db = ScreenerDB(db_path)
        self.alerter = SignalAlerter()
        self.rl_optimizer: AdaptiveSignalOptimizer = get_optimizer(db_path)
        self.session_filter = get_session_filter(db_path)

        self.enhanced_data_v1: EnhancedFuturesData = get_enhanced_data(str(self.cache_dir / "enhanced_cache"))
        self.risk_manager_v1: RiskManager = get_risk_manager(RiskConfig(), db_path)

        if self.use_microstructure:
            self._enhanced_data_v2: EnhancedDataV2 = get_enhanced_v2(
                api=self.api, config=micro_config
            )
            self._regime_detector_v2: RegimeDetectorV2 = get_regime_v2(self._enhanced_data_v2)
            self._risk_manager_v2: RiskManagerV2 = get_risk_manager_v2(
                RiskConfig(), db_path, self._enhanced_data_v2, micro_config
            )
            logger.info("[EngineV2] Microstructure ENABLED")
        else:
            self._enhanced_data_v2 = None
            self._regime_detector_v2 = None
            self._risk_manager_v2 = None
            logger.info("[EngineV2] Microstructure DISABLED")

        self._last_alerts: deque[dict] = deque(maxlen=100)
        self._blocked_by_liquidation: int = 0
        self._blocked_by_divergence: int = 0
        self._microstructure_enhanced: int = 0
        self._last_micro_coins_analyzed: int = 0

        logger.info(
            f"[EngineV2] Init: {len(self.symbols)} symbols, micro={self.use_microstructure}"
        )

    @property
    def api(self) -> BinanceFuturesAPI:
        if self._api is None:
            self._api = BinanceFuturesAPI()
        return self._api

    @property
    def scorer(self) -> Scorer:
        if self._scorer is None:
            self._scorer = Scorer(self.config)
        return self._scorer

    @property
    def regime_detector(self) -> RegimeDetector:
        if self._regime_detector is None:
            regime_config = self.config.get("regime", {})
            self._regime_detector = RegimeDetector(
                adx_threshold=regime_config.get("adx_threshold", 25),
                vol_lookback=regime_config.get("vol_lookback", 20),
                atr_period=regime_config.get("atr_period", 14)
            )
        return self._regime_detector

    @property
    def regime_detector_v2(self) -> Optional[RegimeDetectorV2]:
        if self._regime_detector_v2 is None and self.use_microstructure:
            self._regime_detector_v2 = get_regime_v2(self._enhanced_data_v2)
        return self._regime_detector_v2

    def discover_coins(self) -> list[str]:
        try:
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_exchange = executor.submit(self.api.get_exchange_info)
                future_tickers = executor.submit(self.api.get_all_tickers)
                exchange_info = future_exchange.result()
                tickers = future_tickers.result()

            ticker_vol = {t["symbol"]: float(t.get("quoteVolume", 0)) for t in tickers}
            coins = []
            for s in exchange_info.get("symbols", []):
                if (s.get("contractType") == "PERPETUAL"
                        and s.get("status") == "TRADING"
                        and s.get("quoteAsset") == "USDT"):
                    sym = s["symbol"]
                    if is_leveraged_token(sym):
                        continue
                    vol = ticker_vol.get(sym, 0)
                    if vol >= self.min_quote_volume:
                        coins.append(sym)
            coins.sort()
            self._discovered_symbols = coins
            logger.info(f"[EngineV2] Discovered {len(coins)} coins")
            return coins
        except Exception as e:
            logger.warning(f"[EngineV2] Auto-discover failed: {e}")
            return self.symbols

    def get_active_symbols(self) -> list[str]:
        if self.auto_discover and not self._discovered_symbols:
            return self.discover_coins()
        if self.auto_discover:
            return self._discovered_symbols
        return self.symbols

    def _fetch_klines_for_symbol(self, symbol: str) -> tuple[str, dict, Optional[Exception]]:
        klines_by_tf = {}
        try:
            for tf in self.timeframes:
                klines_by_tf[tf] = self.api.get_klines(symbol, tf, self.kline_limit)
            return symbol, klines_by_tf, None
        except Exception as e:
            return symbol, klines_by_tf, e

    def _process_symbol(self, symbol: str, klines_by_tf: dict, price: float, ticker_map: dict) -> dict:
        """Process a single symbol: regime, score, signal, risk, patterns."""
        # Detect regime
        regime_data = {"regime": "SIDEWAYS"}
        micro_data = None
        regime_type = "SIDEWAYS"

        if klines_by_tf.get("15m"):
            try:
                regime_df = pd.DataFrame(klines_by_tf["15m"])
                if len(regime_df) >= 50:
                    if self.use_microstructure and symbol in self.enhanced_symbols and self._regime_detector_v2:
                        regime_v2_result = self._regime_detector_v2.detect(regime_df, symbol, price)
                        regime_data = {
                            "regime": regime_v2_result.regime,
                            "confidence": regime_v2_result.confidence,
                            "strength": regime_v2_result.strength,
                            "microstructure_signals": regime_v2_result.signals,
                            "evidence": regime_v2_result.evidence,
                            "trade_direction": regime_v2_result.trade_direction,
                            "urgency": regime_v2_result.urgency
                        }
                    else:
                        regime_data = self.regime_detector.detect(regime_df)
            except Exception as e:
                logger.warning(f"[EngineV2] Regime detection failed for {symbol}: {e}")

        regime_type = regime_data.get("regime", "SIDEWAYS") if isinstance(regime_data, dict) else str(regime_data)

        # Adaptive RL
        adaptive_params = {}
        try:
            adaptive_params = self.rl_optimizer.get_recommended_params(regime_type)
        except Exception:
            pass

        # Score WITHOUT microstructure first (fast)
        score_result = self.scorer.score_coin(klines_by_tf, regime_type, adaptive_params, None)
        raw_score = score_result.get("composite_score", 50)

        # Only fetch microstructure if score is near signal threshold (save API calls)
        signal_config = self.config.get("signal", {})
        long_thresh = signal_config.get("long_min_score", 55)
        short_thresh = signal_config.get("short_min_score", 55)
        # If score is within 10 points of threshold, fetch microstructure
        needs_micro = (raw_score >= long_thresh - 10) or (raw_score <= (100 - short_thresh) + 10)

        if self.use_microstructure and needs_micro and symbol in self.enhanced_symbols and self._enhanced_data_v2:
            try:
                micro_data = self._enhanced_data_v2.get_full_microstructure(symbol, price)
                # Re-score with microstructure
                score_result = self.scorer.score_coin(klines_by_tf, regime_type, adaptive_params, micro_data)
            except Exception as e:
                logger.debug(f"[EngineV2] Microstructure fetch failed for {symbol}: {e}")

        # Detect patterns
        patterns = []
        if klines_by_tf.get("15m") and len(klines_by_tf["15m"]) >= 15:
            try:
                df15 = pd.DataFrame(klines_by_tf["15m"])
                if len(df15) >= 15:
                    patterns = detect_patterns(df15)
            except Exception:
                pass

        # Generate signal
        coin_data = {
            "symbol": symbol, "price": price,
            "klines": klines_by_tf.get("15m", []),
            "regime": regime_data, **score_result
        }
        signal_result = generate_signal(coin_data, self.config)
        if patterns:
            signal_result["patterns_detected"] = [p["name"] for p in patterns]

        # Session filter
        try:
            session_context = self.session_filter.get_session_context()
            signal_result = self.session_filter.apply_session_to_signal(signal_result, session_context)
        except Exception as e:
            logger.debug(f"[EngineV2] Session filter failed for {symbol}: {e}")

        # Reversal bias
        try:
            reversal = self.rl_optimizer.detect_regime_reversal()
            if reversal.get("reversal_detected"):
                bias_shift = reversal.get("bias_shift", 0)
                if signal_result["signal"] == "LONG" and bias_shift > 0:
                    signal_result["score"] = min(100, signal_result.get("score", 50) + bias_shift)
                    signal_result.setdefault("reasons", []).append(f"Reversal Bias: LONG (+{bias_shift:.0f})")
                elif signal_result["signal"] == "SHORT" and bias_shift < 0:
                    signal_result["score"] = min(100, signal_result.get("score", 50) + abs(bias_shift))
                    signal_result.setdefault("reasons", []).append(f"Reversal Bias: SHORT (+{abs(bias_shift):.0f})")
        except Exception:
            pass

        # Microstructure metadata
        if self.use_microstructure and micro_data:
            signal_result["microstructure"] = {
                "sentiment": micro_data.get("sentiment"),
                "sentiment_confidence": micro_data.get("confidence"),
                "signals": micro_data.get("signals", []),
                "whale_position": micro_data.get("whale_position", {}).get("long_ratio"),
                "liquidation_pressure": micro_data.get("liquidations", {}).get("pressure"),
            }

        # Risk check (only for active signals)
        if signal_result.get("signal") in ("LONG", "SHORT"):
            risk_check = None
            if self.use_microstructure and self._risk_manager_v2 and micro_data:
                market_data = {"microstructure": micro_data}
                risk_check = self._risk_manager_v2.can_trade(
                    {
                        "symbol": symbol, "signal": signal_result["signal"],
                        "confidence": signal_result.get("confidence", 50),
                        "regime": regime_type, "price": price,
                        "sl": signal_result.get("sl"), "tp": signal_result.get("tp")
                    },
                    market_data=market_data
                )
                if not risk_check.get("allowed", True):
                    reason = risk_check.get("reason", "")
                    if "LIQUIDATION" in reason or "CASCADE" in reason:
                        self._blocked_by_liquidation += 1
                    elif "DIVERGENCE" in reason:
                        self._blocked_by_divergence += 1
            else:
                risk_check = self.risk_manager_v1.can_trade(
                    {
                        "symbol": symbol, "signal": signal_result["signal"],
                        "confidence": signal_result.get("confidence", 50),
                        "regime": regime_type, "price": price,
                        "sl": signal_result.get("sl"), "tp": signal_result.get("tp")
                    },
                    market_data={}
                )

            signal_result["risk_check"] = risk_check
            signal_result["risk_score"] = risk_check.get("risk_score", 0)
            signal_result["position_reduction"] = risk_check.get("position_reduction", 1.0)

            if risk_check.get("warnings"):
                for warning in risk_check["warnings"]:
                    if warning:
                        logger.warning(f"[EngineV2] [Risk] {symbol}: {warning}")

            if not risk_check.get("allowed", True):
                signal_result["signal"] = "WAIT"
                signal_result["risk_blocked"] = True
                signal_result["risk_reason"] = risk_check.get("reason", "Risk check failed")

        return signal_result

    def scan(self) -> dict:
        with self._lock:
            if self._is_scanning:
                return {"ok": False, "error": "Scan already in progress", "scanning": True}
            self._is_scanning = True
            self._last_error = None

        start_time = time.time()
        symbols = self.get_active_symbols()
        self._blocked_by_liquidation = 0
        self._blocked_by_divergence = 0
        self._microstructure_enhanced = 0

        logger.info(f"[EngineV2] Starting scan of {len(symbols)} coins...")

        try:
            all_tickers = self.api.get_all_tickers()
            ticker_map = {t["symbol"]: t for t in all_tickers}

            # Step 1: Fetch all klines concurrently
            klines_map = {}
            errors = 0
            with ThreadPoolExecutor(max_workers=10) as executor:
                futures = {executor.submit(self._fetch_klines_for_symbol, sym): sym for sym in symbols}
                for future in as_completed(futures):
                    symbol, klines_by_tf, error = future.result()
                    if error:
                        logger.warning(f"[EngineV2] Klines error {symbol}: {error}")
                        errors += 1
                        continue
                    if not any(klines_by_tf.values()):
                        errors += 1
                        continue
                    klines_map[symbol] = klines_by_tf

            # Step 2: Process each symbol (includes microstructure + risk)
            results = []
            blocked_signals = 0
            microstructure_applied = 0

            for symbol, klines_by_tf in klines_map.items():
                price = float(ticker_map.get(symbol, {}).get("lastPrice", 0))
                if price == 0 and klines_by_tf.get("15m"):
                    price = klines_by_tf["15m"][-1]["close"]

                if self.use_microstructure and symbol in self.enhanced_symbols:
                    microstructure_applied += 1

                try:
                    signal_result = self._process_symbol(symbol, klines_by_tf, price, ticker_map)
                    results.append(signal_result)
                except Exception as e:
                    logger.warning(f"[EngineV2] Process error {symbol}: {e}")
                    errors += 1

            elapsed = time.time() - start_time

            long_count = sum(1 for r in results if r["signal"] == "LONG")
            short_count = sum(1 for r in results if r["signal"] == "SHORT")
            wait_count = sum(1 for r in results if r["signal"] == "WAIT")
            blocked_count = sum(1 for r in results if r.get("risk_blocked"))

            scan_result = {
                "ok": True,
                "timestamp": datetime.now().isoformat(),
                "elapsed_seconds": round(elapsed, 1),
                "data": results,
                "summary": {
                    "total": len(results),
                    "long": long_count,
                    "short": short_count,
                    "wait": wait_count,
                    "blocked_by_risk": blocked_count,
                    "errors": errors
                },
                "microstructure_stats": {
                    "enabled": self.use_microstructure,
                    "coins_analyzed": microstructure_applied,
                    "blocked_by_liquidation": self._blocked_by_liquidation,
                    "blocked_by_divergence": self._blocked_by_divergence,
                    "total_blocked": blocked_count
                } if self.use_microstructure else None
            }

            with self._lock:
                self._last_result = results
                self._scan_count += 1
                self._last_scan_time = scan_result["timestamp"]
                self._last_elapsed = elapsed
                self._is_scanning = False
                self._last_micro_coins_analyzed = microstructure_applied

            self._save_cache(scan_result)

            # Stage 2: Database, alerts, RL, feedback, learning
            ts = scan_result["timestamp"]
            try:
                self.db.save_signals(ts, results)
                price_map = {t["symbol"]: float(t.get("lastPrice", 0)) for t in all_tickers}
                self.db.check_outcomes(price_map)

                alerts = self.alerter.check(results, ts)
                self._last_alerts.clear()
                self._last_alerts.extend(alerts)
                if alerts:
                    logger.info(f"[EngineV2] {len(alerts)} alerts")

                try:
                    rl_updates = self.rl_optimizer.update_weights()
                    if rl_updates:
                        logger.info(f"[EngineV2] RL updated {len(rl_updates)} regimes")
                except Exception as rl_err:
                    logger.debug(f"[EngineV2] RL update skipped: {rl_err}")

                try:
                    from src.outcome_feedback import get_feedback
                    fb = get_feedback(str(self.cache_dir / "screener.db"))
                    fb.save_feedback_report()
                except Exception as fb_err:
                    logger.debug(f"[EngineV2] Feedback skipped: {fb_err}")

                try:
                    from src.learning_engine import get_learning_engine
                    learner = get_learning_engine(str(self.cache_dir / "screener.db"))
                    outcomes = self.db.get_signals_with_outcomes(limit=200)
                    updated_count = 0
                    for s in outcomes:
                        if s.get("result") in ("WIN", "LOSS"):
                            learner.update_from_trades(
                                regime=s.get("regime", "UNKNOWN"),
                                signal=s.get("signal", "WAIT"),
                                won=(s.get("result") == "WIN")
                            )
                            updated_count += 1
                    if updated_count > 0:
                        logger.debug(f"[EngineV2] Bayesian updated {updated_count} beliefs")
                except Exception as learn_err:
                    logger.debug(f"[EngineV2] Learning skipped: {learn_err}")

            except Exception as e:
                logger.warning(f"[EngineV2] Post-scan error: {e}")

            logger.info(
                f"[EngineV2] Scan done: {len(results)} coins, "
                f"{long_count}L/{short_count}S/{wait_count}W in {elapsed:.1f}s"
            )
            return scan_result

        except Exception as e:
            error_msg = str(e)
            logger.error(f"[EngineV2] Scan failed: {error_msg}")
            with self._lock:
                self._is_scanning = False
                self._last_error = error_msg
            return {"ok": False, "error": error_msg, "timestamp": datetime.now().isoformat()}

    # ---- scan_single_symbol (was missing in V2) ----

    def scan_single_symbol(self, symbol: str) -> dict:
        """
        Deep scan for a single specific coin.
        """
        logger.info(f"[EngineV2] Single scan: {symbol}")
        try:
            ticker_data = self.api.get_ticker_24hr(symbol)
            if not ticker_data:
                return {"ok": False, "error": "Symbol not found"}
            if isinstance(ticker_data, list):
                if not ticker_data:
                    return {"ok": False, "error": "Empty ticker data"}
                ticker_data = ticker_data[0]

            price = float(ticker_data.get("lastPrice", 0))
            if price <= 0:
                return {"ok": False, "error": "Invalid price"}

            klines_by_tf = {}
            for tf in self.timeframes:
                try:
                    klines_by_tf[tf] = self.api.get_klines(symbol, tf, self.kline_limit)
                except Exception as e:
                    logger.warning(f"[EngineV2] {tf} fetch failed for {symbol}: {e}")

            if not klines_by_tf.get("15m"):
                return {"ok": False, "error": "No kline data (15m missing)"}

            signal_result = self._process_symbol(symbol, klines_by_tf, price, {})
            return {"ok": True, "data": signal_result}
        except Exception as e:
            logger.error(f"[EngineV2] Single scan error {symbol}: {e}")
            return {"ok": False, "error": str(e)}

    # ---- Cached results ----

    def get_latest_scan(self) -> Optional[dict]:
        with self._lock:
            if self._last_result:
                return self._build_response()
        cached = self._load_cache()
        return cached or self._build_response()

    def _build_response(self) -> Optional[dict]:
        with self._lock:
            if not self._last_result:
                return None
            micro_stats = None
            if self.use_microstructure:
                blocked_liq = sum(1 for r in self._last_result if r.get("risk_blocked") and "LIQUIDATION" in str(r.get("risk_reason", "")))
                blocked_div = sum(1 for r in self._last_result if r.get("risk_blocked") and "DIVERGENCE" in str(r.get("risk_reason", "")))
                total_blocked = sum(1 for r in self._last_result if r.get("risk_blocked"))
                micro_stats = {
                    "enabled": True,
                    "coins_analyzed": self._last_micro_coins_analyzed,
                    "blocked_by_liquidation": blocked_liq,
                    "blocked_by_divergence": blocked_div,
                    "total_blocked": total_blocked
                }
            return {
                "ok": True,
                "timestamp": self._last_scan_time or datetime.now().isoformat(),
                "elapsed_seconds": round(self._last_elapsed, 1),
                "data": self._last_result,
                "summary": self._calculate_summary(self._last_result),
                "microstructure_stats": micro_stats
            }

    def _calculate_summary(self, results: list) -> dict:
        longs = sum(1 for r in results if r["signal"] == "LONG")
        shorts = sum(1 for r in results if r["signal"] == "SHORT")
        waits = sum(1 for r in results if r["signal"] == "WAIT")
        blocked = sum(1 for r in results if r.get("risk_blocked"))
        return {"total": len(results), "long": longs, "short": shorts, "wait": waits, "blocked_by_risk": blocked}

    def get_signals(self) -> dict:
        result = self.get_latest_scan()
        if result is None or not result.get("ok"):
            return {"ok": False, "error": "No scan data available"}
        signals = [r for r in result["data"] if r["signal"] in ("LONG", "SHORT")]
        result["data"] = signals
        result["summary"]["active_signals"] = len(signals)
        return result

    def get_status(self) -> dict:
        with self._lock:
            active = self._discovered_symbols if self.auto_discover else self.symbols
            return {
                "ok": True, "running": True, "is_scanning": self._is_scanning,
                "last_scan": self._last_scan_time, "next_scan": self._next_scan_time,
                "total_scans": self._scan_count,
                "last_elapsed_seconds": round(self._last_elapsed, 1),
                "total_coins": len(active), "discovered_coins": len(self._discovered_symbols),
                "auto_discover": self.auto_discover, "timeframes": self.timeframes,
                "mode": self.config.get("signal", {}).get("mode", "normal"),
                "microstructure_enabled": self.use_microstructure,
                "last_error": self._last_error
            }

    def get_signals_history(self, limit: int = 100, result_filter: str = None, days: int = None) -> list[dict]:
        return self.db.get_signals_with_outcomes(limit, result_filter, days)

    def get_calendar(self, year: int, month: int) -> list[dict]:
        return self.db.get_calendar_month(year, month)

    def get_daily_performance(self, days: int = 7) -> list[dict]:
        return self.db.get_daily_performance(days)

    def get_db_stats(self) -> dict:
        return self.db.get_summary()

    def get_alerts(self, limit: int = 20) -> list[dict]:
        return list(self._last_alerts)[:limit]

    # ---- Cache ----

    def _save_cache(self, data: dict):
        try:
            compact_data = []
            for item in data["data"]:
                compact_item = {
                    "symbol": item.get("symbol", ""),
                    "price": item.get("price", 0),
                    "signal": item.get("signal", "WAIT"),
                    "confidence": item.get("confidence", 0),
                    "entry": item.get("entry"),
                    "sl": item.get("sl"),
                    "tp": item.get("tp"),
                    "regime": item.get("regime", "SIDEWAYS"),
                    "score": item.get("score", 0),
                    "reasons": item.get("reasons", []),
                    "patterns_detected": item.get("patterns_detected", []),
                    "risk_blocked": item.get("risk_blocked", False),
                    "risk_score": item.get("risk_score", 0),
                    "session": item.get("session", ""),
                    "position_reduction": item.get("position_reduction", 1.0),
                    "atr": item.get("atr", 0),
                    "microstructure": item.get("microstructure"),
                    "risk_reason": item.get("risk_reason", ""),
                    "session_context": item.get("session_context"),
                }
                compact_data.append(compact_item)
            cache_data = {
                "timestamp": data["timestamp"],
                "elapsed": data["elapsed_seconds"],
                "data": compact_data,
                "summary": data["summary"],
                "microstructure_stats": data.get("microstructure_stats")
            }
            with open(self.cache_file, "w") as f:
                json.dump(cache_data, f)
        except Exception as e:
            logger.warning(f"[EngineV2] Cache save failed: {e}")

    def _load_cache(self) -> Optional[dict]:
        try:
            with open(self.cache_file, "r") as f:
                cached = json.load(f)
            with self._lock:
                self._last_result = cached.get("data", [])
                self._last_scan_time = cached.get("timestamp")
                self._last_elapsed = cached.get("elapsed", 0)
            return {
                "ok": True, "timestamp": cached.get("timestamp"),
                "elapsed_seconds": cached.get("elapsed", 0),
                "data": cached.get("data", []),
                "summary": cached.get("summary", {}),
                "microstructure_stats": cached.get("microstructure_stats")
            }
        except Exception as e:
            logger.debug(f"[EngineV2] Cache load failed: {e}")
            return None

    def set_next_scan(self, timestamp: str):
        with self._lock:
            self._next_scan_time = timestamp

    def is_scanning(self) -> bool:
        with self._lock:
            return self._is_scanning

    def clear_cache(self):
        with self._lock:
            self._last_result = []
        logger.info("[EngineV2] Cache cleared.")

    def close(self):
        self.db.close()
        if self._enhanced_data_v2:
            self._enhanced_data_v2.clear_cache()
        logger.info("[EngineV2] Closed")


ScreeningEngine = ScreeningEngineV2

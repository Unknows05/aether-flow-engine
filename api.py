"""
Coin Screener API Server — FastAPI + Background Scheduler
Exposes screening engine as REST API on localhost:8000.
Includes Error Hardening and Single Scan Endpoint.
"""
import sys
import yaml
import logging
import asyncio
from datetime import datetime, timedelta
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse, FileResponse
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from concurrent.futures import ThreadPoolExecutor
import functools

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from src.engine_v2 import ScreeningEngineV2 as ScreeningEngine
from src.liquidation import liquidation_heatmap, update_liquidation_data

# ---- Globals ----
engine = None
scheduler = None
config = {}
_background_tasks = set()
_scan_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan")

# ---- Logging ----
Path("data").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler("data/api.log"),
        logging.StreamHandler(sys.stdout),
    ]
)
logger = logging.getLogger(__name__)

# ---- Lifecycle ----

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown lifecycle."""
    global engine, scheduler, config

    # Load config
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    # Initialize engine
    engine = ScreeningEngine(config, cache_dir="data")
    logger.info("[API] ScreeningEngine initialized")

    # Start scheduler (runs in background)
    scheduler = AsyncIOScheduler()
    interval_minutes = config.get("scan", {}).get("interval_minutes", 15)

    scheduler.add_job(
        auto_scan,
        "interval",
        minutes=interval_minutes,
        id="auto_scan",
        name=f"Auto-screen every {interval_minutes} minutes",
        replace_existing=True,
    )
    # Add outcome checking every minute
    scheduler.add_job(
        auto_check_outcomes,
        "interval",
        minutes=1,
        id="outcome_check",
        name="Check signal outcomes every minute",
        replace_existing=True,
    )
    scheduler.start()

    # Update engine with next scan time
    next_run = datetime.now() + timedelta(minutes=interval_minutes)
    engine.set_next_scan(next_run.isoformat())

    logger.info(
        f"[API] Scheduler started — scanning every {interval_minutes} minutes"
    )
    logger.info(f"[API] Next scan at: {next_run.strftime('%H:%M:%S')}")
    
    # Trigger initial scan so dashboard isn't empty
    asyncio.create_task(engine.scan())

    yield  # Server is running

    # Shutdown
    logger.info("[API] Shutting down...")
    if scheduler:
        scheduler.shutdown(wait=False)
    if engine:
        engine.close()
    logger.info("[API] Shutdown complete")


# ---- Background Task ----

async def auto_scan():
    """Background auto-scan job — runs scan in thread pool to not block API."""
    loop = asyncio.get_event_loop()
    try:
        logger.info("[Scheduler] Triggering auto-scan...")
        # Run async scan directly
        result = await engine.scan()
        if result.get("ok"):
            interval = config.get("scan", {}).get("interval_minutes", 15)
            next_run = datetime.now() + timedelta(minutes=interval)
            engine.set_next_scan(next_run.isoformat())
            logger.info(
                f"[Scheduler] Auto-scan complete: {result['summary']} "
                f"(next: {next_run.strftime('%H:%M:%S')})"
            )
        else:
            logger.error(f"[Scheduler] Auto-scan failed: {result.get('error')}")
    except Exception as e:
        logger.error(f"[Scheduler] Auto-scan error: {e}")

async def auto_check_outcomes():
    """Check OPEN signals against current prices every minute."""
    try:
        # Get symbols with open signals
        open_symbols = engine.db.get_open_signal_symbols()
        if not open_symbols:
            return
        
        # Fetch current prices via Binance API (24hr ticker)
        loop = asyncio.get_event_loop()
        try:
            ticker_data = await loop.run_in_executor(None, engine.api.get_24h_ticker)
            prices = {t["symbol"]: float(t["lastPrice"]) for t in ticker_data if t["symbol"] in open_symbols}
        except Exception as e:
            logger.warning(f"[Scheduler] Price fetch failed: {e}")
            return
        
        if prices:
            updated = await engine.db.check_outcomes(prices)
            if updated > 0:
                logger.info(f"[Scheduler] Checked outcomes: {updated} signals updated")
                # Update learning engine with outcomes
                # Fetch updated signals with outcomes and update learning engine
                conn = engine.db.conn
                c = conn.cursor()
                c.execute("""
                    SELECT regime, signal, result FROM signals 
                    WHERE result IN ('WIN', 'LOSS') 
                    ORDER BY exit_timestamp DESC LIMIT ?
                """, (updated,))
                for row in c.fetchall():
                    engine.learning_engine.update_from_trades(row["regime"], row["signal"], row["result"] == "WIN")
    except Exception as e:
        logger.error(f"[Scheduler] Outcome check error: {e}")


# ---- FastAPI App ----

from fastapi.security import APIKeyHeader
from fastapi import Security, HTTPException, status

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

async def verify_api_key(api_key: str = Security(api_key_header)):
    """Verify API key for protected endpoints."""
    if not config.get("api", {}).get("auth_enabled", False):
        return True
    expected_key = config.get("api", {}).get("api_key", "")
    if api_key == expected_key:
        return True
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing API key",
    )

app = FastAPI(
    title="Coin Screener API",
    description="Deep screening system for Binance USDT-M Futures.",
    version="2.0.0",
    lifespan=lifespan,
    dependencies=[Security(verify_api_key)]
)

# Health check - no auth required
@app.get("/health")
async def health():
    """Health check with V2 microstructure status."""
    status = {
        "status": "ok", 
        "service": "coin-screener", 
        "version": "2.0.0",
        "features": {
            "microstructure_v2": False,
            "real_liquidations": False,
            "whale_tracking": False,
            "regime_v2": False
        },
        "config": {
            "symbols_count": len(engine.symbols) if engine else 0,
            "enhanced_symbols_count": len(engine.enhanced_symbols) if engine and hasattr(engine, 'enhanced_symbols') else 0,
            "microstructure_enabled": False
        }
    }
    
    # Add V2 status if engine initialized
    if engine:
        status["config"]["microstructure_enabled"] = getattr(engine, 'use_microstructure', False)
        status["config"]["scan_count"] = getattr(engine, '_scan_count', 0)
        status["config"]["last_scan"] = getattr(engine, '_last_scan_time', None)
        
        # Feature flags
        use_micro = getattr(engine, 'use_microstructure', False)
        status["features"]["microstructure_v2"] = use_micro
        status["features"]["real_liquidations"] = use_micro and getattr(engine, '_enhanced_data_v2', None) is not None
        status["features"]["whale_tracking"] = use_micro and getattr(engine, '_enhanced_data_v2', None) is not None
        status["features"]["regime_v2"] = use_micro and getattr(engine, '_regime_detector_v2', None) is not None
    
    return status


@app.post("/api/scan")
async def trigger_scan():
    """Trigger an immediate screening scan."""
    if engine.is_scanning():
        return {"ok": False, "error": "Scan already in progress"}
    # Run scan directly as it's now async and non-blocking
    task = asyncio.create_task(engine.scan())
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)
    return {"ok": True, "message": "Scan triggered"}


@app.get("/api/scan/latest")
async def get_latest_scan():
    """Get the most recent scan result."""
    try:
        result = engine.get_latest_scan()
        if result is None:
            return JSONResponse(status_code=404, content={"ok": False, "error": "No scan data available."})
        return result
    except Exception as e:
        return {"ok": False, "error": str(e)}


import time

_sentiment_cache = {"data": None, "last_fetched": 0, "prev_btc_dom": None}

@app.get("/api/market/sentiment")
async def get_market_sentiment():
    """Fetch global market metrics from CoinGecko (with 5-minute cache)."""
    global _sentiment_cache
    now = time.time()
    
    # Return cache if less than 5 minutes old
    if _sentiment_cache["data"] and (now - _sentiment_cache["last_fetched"]) < 300:
        return {"ok": True, "data": _sentiment_cache["data"]}
        
    try:
        # Fetch global data from CoinGecko
        async with httpx.AsyncClient(timeout=10) as client:
            cg_res = await client.get("https://api.coingecko.com/api/v3/global")
            cg_res.raise_for_status()
            cg_data = cg_res.json()["data"]
            
            # Fetch BTC Price from Binance
            binance_res = await client.get("https://fapi.binance.com/fapi/v1/ticker/price?symbol=BTCUSDT")
            binance_res.raise_for_status()
            btc_price = float(binance_res.json()["price"])
    
        total_cap = cg_data["total_market_cap"]["usd"]
        btc_dom = cg_data["market_cap_percentage"].get("btc", 0)
        eth_dom = cg_data["market_cap_percentage"].get("eth", 0)
        usdt_dom = cg_data["market_cap_percentage"].get("usdt", 0)
        
        # Calculate BTC dominance change
        btc_dom_change = 0.0
        if _sentiment_cache["prev_btc_dom"] is not None:
            btc_dom_change = (btc_dom - _sentiment_cache["prev_btc_dom"]) / 100  # Convert to decimal
        _sentiment_cache["prev_btc_dom"] = btc_dom
        
        # Calculate TOTAL2 and TOTAL3
        btc_cap = total_cap * (btc_dom / 100)
        eth_cap = total_cap * (eth_dom / 100)
        total2 = total_cap - btc_cap
        total3 = total2 - eth_cap
        
        # Determine Master Bias (BTC Price Trend - Simplified for now based on MA or just raw price)
        # We will let the frontend UI determine the actual 'Risk' based on the hierarchy rules provided.
        
        sentiment_data = {
            "btc_price": btc_price,
            "btc_dom": round(btc_dom, 2),
            "btc_dom_change": round(btc_dom_change, 4),  # ADD THIS
            "usdt_dom": round(usdt_dom, 2),
            "total2": total2,
            "total3": total3,
            "total_cap": total_cap
        }
        
        _sentiment_cache["data"] = sentiment_data
        _sentiment_cache["last_fetched"] = now
        
        return {"ok": True, "data": sentiment_data}
    except Exception as e:
        logger.error(f"Sentiment API Error: {e}")
        # Return fallback or old cache
        if _sentiment_cache["data"]:
            return {"ok": True, "data": _sentiment_cache["data"], "cached": True}
        return {"ok": False, "error": str(e)}

@app.get("/api/signals")
async def get_signals():
    """Get only coins with active LONG or SHORT signals."""
    return engine.get_signals()


@app.get("/api/status")
async def get_status():
    """Get system status."""
    return engine.get_status()


@app.get("/api/alerts")
async def get_alerts(limit: int = 50):
    """
    Get Active Signals (Synced with Dashboard).
    Returns signals that are currently OPEN (not WAIT).
    """
    try:
        # Get latest scan result
        scan_result = engine.get_latest_scan()
        if not scan_result or not scan_result.get("ok"):
            return {"ok": True, "data": []}
            
        # Filter only active signals (LONG or SHORT)
        active_signals = [s for s in scan_result.get("data", []) if s.get("signal") in ("LONG", "SHORT")]
        
        # Sort by confidence descending
        active_signals.sort(key=lambda x: x.get("confidence", 0), reverse=True)
        
        return {"ok": True, "data": active_signals[:limit]}
    except Exception as e:
        logger.error(f"Alert API Error: {e}")
        return {"ok": True, "data": []}


@app.get("/api/db/stats")
async def get_db_stats():
    """Get overall statistics."""
    try:
        return {"ok": True, "stats": engine.get_db_stats()}
    except Exception:
        return {"ok": True, "stats": {"wins": 0, "losses": 0, "win_rate": 0}}


@app.get("/api/rl/performance")
async def get_rl_performance(days: int = 7):
    """
    Get RL adaptive performance analysis.
    Returns performance metrics per regime with Kelly Criterion and Expectancy.
    """
    try:
        # Use engine's RL optimizer directly (avoid duplicate DB connections)
        optimizer = engine.rl_optimizer
        performance = optimizer.analyze_recent_performance(days=days)
        recommendations = {}
        
        # Generate recommendations per regime
        for regime, data in performance.items():
            if "error" not in data:
                recommendations[regime] = optimizer.get_recommended_params(regime)
        
        return {
            "ok": True,
            "days_analyzed": days,
            "performance": performance,
            "recommendations": recommendations,
            "current_weights": optimizer.current_weights,
        }
    except Exception as e:
        logger.error(f"RL Performance API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/rl/report")
async def get_rl_report():
    """Get human-readable RL analysis report."""
    try:
        optimizer = engine.rl_optimizer
        report = optimizer.generate_report()
        return {"ok": True, "report": report}
    except Exception as e:
        logger.error(f"RL Report API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/session")
async def get_session_info():
    """Get current trading session context."""
    try:
        ctx = engine.session_filter.get_session_context()
        try:
            reversal = engine.rl_optimizer.detect_regime_reversal()
        except Exception:
            reversal = {"detected": False, "reason": "N/A"}
        return {
            "ok": True,
            "session": ctx,
            "reversal": reversal,
        }
    except Exception as e:
        logger.error(f"Session API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/feedback")
async def get_outcome_feedback():
    """Get dynamic outcome feedback — proves the system learns from data."""
    try:
        from src.outcome_feedback import get_feedback
        fb = get_feedback(str(Path("data/screener.db")))
        report = fb.get_report()
        report["ok"] = True
        return report
    except Exception as e:
        logger.error(f"Feedback API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/learning")
async def get_learning_state():
    """Get Bayesian learning state — shows what the system has learned."""
    try:
        from src.learning_engine import get_learning_engine
        engine_learn = get_learning_engine(str(Path("data/screener.db")))
        state = engine_learn.get_report()
        # Add explanation
        explanation = {
            "framework": "Bayesian Beta-Binomial Conjugate",
            "how_it_works": [
                "1. Prior: Beta(2,2) = uniform belief (50% WR)",
                "2. Each WIN: alpha += 1 (more evidence for high WR)",
                "3. Each LOSS: beta += 1 (more evidence for low WR)",
                "4. Posterior: Beta(alpha, beta) = learned WR estimate",
                "5. After 30+ trades: converges to true WR",
                "6. Position size & score penalty derived from posterior",
            ],
            "convergence": "After ~30 trades per combo, believes approach true WR",
            "last_updated": datetime.now().isoformat(),
        }
        return {"ok": True, "beliefs": state, "explanation": explanation}
    except Exception as e:
        logger.error(f"Learning API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/risk/status")
async def get_risk_status():
    """
    Get comprehensive risk management status.
    Returns circuit breaker status, overfitting checks, and risk metrics.
    """
    try:
        from src.risk_manager import get_risk_manager
        rm = get_risk_manager()
        report = rm.get_status_report()
        return {"ok": True, "risk_status": report}
    except Exception as e:
        logger.error(f"Risk Status API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.post("/api/risk/reset")
async def reset_circuit_breaker(manual: bool = True):
    """
    Reset circuit breaker (requires authentication in production).
    """
    try:
        from src.risk_manager import get_risk_manager
        rm = get_risk_manager()
        success = rm.black_swan_protector.reset_circuit_breaker(manual=manual)
        if success:
            return {"ok": True, "message": "Circuit breaker reset successfully"}
        else:
            return {"ok": False, "error": "Could not reset circuit breaker - cooldown period active"}
    except Exception as e:
        logger.error(f"Risk Reset API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.post("/api/learning/reset")
async def reset_learning_weights():
    """
    Reset adaptive learning weights to base values.
    Use this if you suspect the weights have overfit to historical data.
    """
    try:
        import json
        from pathlib import Path
        
        # Reset adaptive weights
        base_weights = {
            "BULL": {"mean_reversion": 0.20, "momentum": 0.35, "volume": 0.20, "volatility": 0.15, "pattern": 0.10},
            "BEAR": {"mean_reversion": 0.30, "momentum": 0.25, "volume": 0.20, "volatility": 0.15, "pattern": 0.10},
            "SIDEWAYS": {"mean_reversion": 0.35, "momentum": 0.20, "volume": 0.15, "volatility": 0.10, "pattern": 0.20},
            "HIGH_VOL": {"mean_reversion": 0.15, "momentum": 0.20, "volume": 0.25, "volatility": 0.30, "pattern": 0.10},
            "DEFAULT": {"mean_reversion": 0.25, "momentum": 0.30, "volume": 0.20, "volatility": 0.15, "pattern": 0.10}
        }
        
        weights_path = Path("data/adaptive_weights.json")
        with open(weights_path, 'w') as f:
            json.dump(base_weights, f, indent=2)
        
        # Also reset Bayesian beliefs in engine
        if hasattr(engine, 'learning_engine'):
            engine.learning_engine.reset_beliefs()
        
        logger.info("[API] Learning weights and beliefs reset to base values")
        return {"ok": True, "message": "Learning weights reset to base values", "weights": base_weights}
    except Exception as e:
        logger.error(f"Learning Reset API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/learning/effectiveness")
async def get_learning_effectiveness():
    """
    Analyze how effective the learning system has been.
    Compares actual performance vs baseline.
    """
    try:
        from src.learning_engine import get_learning_engine
        from src.adaptive_rl import get_optimizer
        
        learner = get_learning_engine(str(Path("data/screener.db")))
        optimizer = get_optimizer(str(Path("data/screener.db")))
        
        # Get beliefs
        beliefs = learner.get_report()
        
        # Calculate learning effectiveness
        total_combos = len(beliefs)
        converged = sum(1 for b in beliefs.values() if b.get('total_trades', 0) >= 30)
        high_confidence = sum(1 for b in beliefs.values() if b.get('confidence', 0) > 50)
        
        # Calculate average WR by regime
        regime_wr = {}
        for key, data in beliefs.items():
            regime = data.get('regime', 'UNKNOWN')
            wr = data.get('wr_estimate', 50)
            if regime not in regime_wr:
                regime_wr[regime] = []
            regime_wr[regime].append(wr)
        
        avg_regime_wr = {r: sum(wrs)/len(wrs) for r, wrs in regime_wr.items()}
        
        # Get current adaptive weights
        current_weights = optimizer.current_weights
        
        return {
            "ok": True,
            "learning_stats": {
                "total_regime_signal_combos": total_combos,
                "converged_beliefs": converged,
                "high_confidence_beliefs": high_confidence,
                "convergence_rate": round(converged / total_combos * 100, 1) if total_combos > 0 else 0
            },
            "average_win_rates_by_regime": avg_regime_wr,
            "current_factor_weights": current_weights,
            "effectiveness_score": round(high_confidence / total_combos * 100, 1) if total_combos > 0 else 0,
            "recommendation": "Learning is working well" if converged >= 4 else "Need more trade data for convergence"
        }
    except Exception as e:
        logger.error(f"Learning Effectiveness API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/signals/history")
async def get_signals_history(limit: int = 100, result: str = None, days: int = None):
    """
    Get signal history from database with SL/TP outcomes.
    Query params:
        result: 'closed' for WIN/LOSS only, 'open' for OPEN only
        days: limit to last N days
    """
    try:
        signals = engine.get_signals_history(limit, result_filter=result, days=days)
        return {"ok": True, "data": signals, "count": len(signals)}
    except Exception as e:
        logger.error(f"Signals History API Error: {e}")
        return {"ok": False, "error": str(e), "data": []}


@app.get("/api/daily-performance")
async def get_daily_performance(days: int = 7):
    """Get daily performance stats (WR, avg SL, avg TP) for time range."""
    try:
        data = engine.get_daily_performance(days)
        return {"ok": True, "data": data, "days": days}
    except Exception as e:
        logger.error(f"Daily Performance API Error: {e}")
        return {"ok": False, "error": str(e), "data": []}


@app.get("/api/calendar/{year}/{month}")
async def get_calendar(year: int, month: int):
    """
    Get calendar view for a month.
    Returns data formatted for Chart.js and Calendar UI.
    """
    try:
        calendar_data = engine.get_calendar(year, month)
        
        # Prepare data for Chart.js (Cumulative PNL & Win Rate)
        chart_data = {
            "labels": [],
            "pnl": [],      # Cumulative Performance Score
            "win_rate": []  # Daily Win Rate %
        }
        
        if calendar_data:
            # Sort by date
            sorted_data = sorted(calendar_data, key=lambda x: x.get("scan_date", ""))
            
            cumulative_score = 0
            for day in sorted_data:
                date_str = day.get("scan_date", "")[5:] # Format: MM-DD
                wr = day.get("win_rate", 0) or 0
                wins = day.get("wins", 0) or 0
                losses = day.get("losses", 0) or 0
                
                # Calculate daily score impact (Wins add, Losses subtract)
                daily_score = wins - losses
                cumulative_score += daily_score
                
                chart_data["labels"].append(date_str)
                chart_data["pnl"].append(cumulative_score)
                chart_data["win_rate"].append(wr)
        
        return {"ok": True, "calendar": calendar_data, "chart_data": chart_data}
    except Exception as e:
        logger.error(f"Calendar API Error: {e}")
        return {"ok": True, "calendar": [], "chart_data": {"labels": [], "pnl": [], "win_rate": []}}


@app.get("/api/refresh")
async def refresh_data():
    """
    Soft Reset: Clears cache and triggers a fresh scan.
    This is the "Force Refresh" button action.
    """
    try:
        if engine.is_scanning():
            return {"ok": False, "error": "Scan already in progress"}
        engine.clear_cache()
        # Trigger scan in background with task tracking
        task = asyncio.create_task(engine.scan())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)
        return {"ok": True, "message": "Cache cleared and new scan started"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.get("/api/scan/single/{symbol}")
async def scan_single_coin(symbol: str):
    """
    Deep Scan for a single coin (Used for Volatile Interaction).
    Performs a full scan (indicators, patterns) for just one coin.
    """
    try:
        symbol = symbol.upper()
        if not symbol.endswith("USDT"):
            symbol += "USDT"

        result = await engine.run_deep_scan(symbol)
        if result.get("ok") is False:
            return result
        return {"ok": True, "data": result}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _is_leveraged_token(symbol: str) -> bool:
    """Check if symbol is a leveraged token (UP/DOWN/BULL/BEAR)."""
    return any(s in symbol for s in ("UP", "DOWN", "BULL", "BEAR"))


@app.get("/api/volatile")
async def get_volatile_coins():
    """
    Detects 'Whale Accumulation' using Volume/Price Divergence.
    Uses async HTTP client for non-blocking I/O.
    """
    url = "https://fapi.binance.com/fapi/v1/ticker/24hr"

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(url)
            response.raise_for_status()
            tickers = response.json()

        anomalies = []
        for t in tickers:
            sym = t.get("symbol", "")
            if not sym.endswith("USDT"):
                continue
            if _is_leveraged_token(sym):
                continue

            quote_vol = float(t.get("quoteVolume", 0))
            price_change = float(t.get("priceChangePercent", 0))

            if quote_vol < 5_000_000:
                continue

            # Whale Anomaly Logic
            anomaly_score = quote_vol / (abs(price_change) + 1)
            if anomaly_score > 1_000_000:
                anomalies.append({
                    "symbol": sym,
                    "price": float(t["lastPrice"]),
                    "volume_24h": quote_vol,
                    "change_24h": price_change,
                    "score": anomaly_score
                })

        anomalies.sort(key=lambda x: x["score"], reverse=True)
        return {"ok": True, "data": anomalies[:15]}
    except Exception as e:
        logger.error(f"Volatile API Error: {e}")
        return {"ok": False, "data": []}


# ---- Liquidation Heatmap Endpoints ----

@app.get("/api/liquidations")
async def get_liquidations():
    """
    Get liquidation heatmap data from Binance.
    Returns top liquidated symbols with long/short breakdown.
    """
    try:
        # Fetch fresh data if needed
        if not liquidation_heatmap.heatmap_data:
            await update_liquidation_data()
        
        heatmap = liquidation_heatmap.calculate_heatmap()
        summary = liquidation_heatmap.get_summary()
        
        return {
            "ok": True,
            "summary": summary,
            "heatmap": heatmap.get("heatmap", []),
            "total_value": heatmap.get("total_value", 0),
            "updated_at": heatmap.get("updated_at")
        }
    except Exception as e:
        logger.error(f"Liquidations API Error: {e}")
        return {"ok": False, "error": str(e), "heatmap": []}


@app.get("/api/liquidations/refresh")
async def refresh_liquidations():
    """Force refresh liquidation data."""
    try:
        await update_liquidation_data()
        heatmap = liquidation_heatmap.calculate_heatmap()
        return {
            "ok": True,
            "message": "Liquidation data refreshed",
            "total_value": heatmap.get("total_value", 0)
        }
    except Exception as e:
        logger.error(f"Refresh Liquidations Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/liquidations/symbol/{symbol}")
async def get_symbol_liquidations(symbol: str):
    """Get liquidation levels for a specific symbol."""
    try:
        symbol = symbol.upper().replace("USDT", "")
        levels = await liquidation_heatmap.get_liquidation_levels(symbol)
        return {"ok": True, "data": levels}
    except Exception as e:
        logger.error(f"Symbol Liquidations Error: {e}")
        return {"ok": False, "error": str(e)}


@app.post("/api/db/clear")
async def clear_database():
    """Clear all signals and daily performance history."""
    try:
        await engine.db.clear_all_data()
        engine.clear_cache()
        return {"ok": True, "message": "Database cleared"}
    except Exception as e:
        return JSONResponse(status_code=500, content={"ok": False, "error": str(e)})


# ---- Dashboard Routes ----

@app.get("/", response_class=FileResponse)
async def read_root():
    """Serves the Screener Pro V2 dashboard."""
    return FileResponse(Path(__file__).parent / "static" / "dashboard.html")


# ---- Run ----

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",  # Allow access from all interfaces
        port=8000,
        reload=False,
        log_level="info"
    )

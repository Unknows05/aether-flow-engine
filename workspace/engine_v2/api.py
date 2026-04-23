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

sys.path.insert(0, str(Path(__file__).parent))

from src.engine_v2 import ScreeningEngineV2 as ScreeningEngine
from src.liquidation import liquidation_heatmap, update_liquidation_data

engine = None
scheduler = None
config = {}
_background_tasks = set()
_scan_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scan")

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, scheduler, config

    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    engine = ScreeningEngine(config, cache_dir="data")
    logger.info("[API] ScreeningEngine initialized")

    scheduler = AsyncIOScheduler()
    interval_minutes = config.get("scan", {}).get("interval_minutes", 15)

    scheduler.add_job(
        auto_scan, "interval", minutes=interval_minutes,
        id="auto_scan", name=f"Auto-screen every {interval_minutes} minutes",
        replace_existing=True,
    )
    scheduler.start()

    next_run = datetime.now() + timedelta(minutes=interval_minutes)
    engine.set_next_scan(next_run.isoformat())
    logger.info(f"[API] Scheduler started — every {interval_minutes}m")
    logger.info(f"[API] Next scan at: {next_run.strftime('%H:%M:%S')}")

    yield

    logger.info("[API] Shutting down...")
    if scheduler:
        scheduler.shutdown(wait=False)
    if engine:
        engine.close()
    logger.info("[API] Shutdown complete")


async def auto_scan():
    loop = asyncio.get_event_loop()
    try:
        logger.info("[Scheduler] Triggering auto-scan...")
        result = await loop.run_in_executor(_scan_executor, engine.scan)
        if result.get("ok"):
            interval = config.get("scan", {}).get("interval_minutes", 15)
            next_run = datetime.now() + timedelta(minutes=interval)
            engine.set_next_scan(next_run.isoformat())
            logger.info(f"[Scheduler] Auto-scan complete: {result['summary']} (next: {next_run.strftime('%H:%M:%S')})")
        else:
            logger.error(f"[Scheduler] Auto-scan failed: {result.get('error')}")
    except Exception as e:
        logger.error(f"[Scheduler] Auto-scan error: {e}")


app = FastAPI(
    title="Coin Screener API",
    description="Deep screening system for Binance USDT-M Futures.",
    version="2.1.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    status = {
        "status": "ok", "service": "coin-screener", "version": "2.1.0",
        "features": {"microstructure_v2": False, "real_liquidations": False, "whale_tracking": False, "regime_v2": False},
        "config": {"symbols_count": len(engine.symbols) if engine else 0, "microstructure_enabled": False}
    }
    if engine:
        status["config"]["microstructure_enabled"] = getattr(engine, 'use_microstructure', False)
        status["config"]["scan_count"] = getattr(engine, '_scan_count', 0)
        status["config"]["last_scan"] = getattr(engine, '_last_scan_time', None)
        use_micro = getattr(engine, 'use_microstructure', False)
        status["features"]["microstructure_v2"] = use_micro
        status["features"]["real_liquidations"] = use_micro and getattr(engine, '_enhanced_data_v2', None) is not None
        status["features"]["whale_tracking"] = use_micro and getattr(engine, '_enhanced_data_v2', None) is not None
        status["features"]["regime_v2"] = use_micro and getattr(engine, '_regime_detector_v2', None) is not None
    return status


@app.post("/api/scan")
async def trigger_scan():
    if engine.is_scanning():
        return {"ok": False, "error": "Scan already in progress"}
    loop = asyncio.get_event_loop()
    # Run blocking scan in thread pool to avoid blocking event loop
    task = loop.run_in_executor(_scan_executor, engine.scan)
    return {"ok": True, "message": "Scan triggered"}


@app.get("/api/scan/latest")
async def get_latest_scan():
    try:
        result = engine.get_latest_scan()
        if result is None:
            return JSONResponse(status_code=404, content={"ok": False, "error": "No scan data available."})
        return result
    except Exception as e:
        return {"ok": False, "error": str(e)}


@app.get("/api/signals")
async def get_signals():
    return engine.get_signals()


@app.get("/api/status")
async def get_status():
    return engine.get_status()


@app.get("/api/alerts")
async def get_alerts(limit: int = 50):
    try:
        scan_result = engine.get_latest_scan()
        if not scan_result or not scan_result.get("ok"):
            return {"ok": True, "data": []}
        active_signals = [s for s in scan_result.get("data", []) if s.get("signal") in ("LONG", "SHORT")]
        active_signals.sort(key=lambda x: x.get("confidence", 0), reverse=True)
        return {"ok": True, "data": active_signals[:limit]}
    except Exception as e:
        logger.error(f"Alert API Error: {e}")
        return {"ok": True, "data": []}


@app.get("/api/db/stats")
async def get_db_stats():
    try:
        return {"ok": True, "stats": engine.get_db_stats()}
    except Exception:
        return {"ok": True, "stats": {"wins": 0, "losses": 0, "win_rate": 0}}


@app.get("/api/rl/performance")
async def get_rl_performance(days: int = 7):
    try:
        optimizer = engine.rl_optimizer
        performance = optimizer.analyze_recent_performance(days=days)
        recommendations = {}
        for regime, data in performance.items():
            if "error" not in data:
                recommendations[regime] = optimizer.get_recommended_params(regime)
        return {"ok": True, "days_analyzed": days, "performance": performance, "recommendations": recommendations, "current_weights": optimizer.current_weights}
    except Exception as e:
        logger.error(f"RL Performance API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/rl/report")
async def get_rl_report():
    try:
        report = engine.rl_optimizer.generate_report()
        return {"ok": True, "report": report}
    except Exception as e:
        logger.error(f"RL Report API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/session")
async def get_session_info():
    try:
        ctx = engine.session_filter.get_session_context()
        reversal = engine.rl_optimizer.detect_regime_reversal()
        return {"ok": True, "session": ctx, "reversal": reversal}
    except Exception as e:
        logger.error(f"Session API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/feedback")
async def get_outcome_feedback():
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
    try:
        from src.learning_engine import get_learning_engine
        engine_learn = get_learning_engine(str(Path("data/screener.db")))
        state = engine_learn.get_report()
        explanation = {
            "framework": "Bayesian Beta-Binomial Conjugate",
            "how_it_works": [
                "1. Prior: Beta(2,2) = uniform belief (50% WR)",
                "2. Each WIN: alpha += 1",
                "3. Each LOSS: beta += 1",
                "4. Posterior: Beta(alpha, beta) = learned WR",
                "5. After 30+ trades: converges to true WR",
            ],
            "last_updated": datetime.now().isoformat(),
        }
        return {"ok": True, "beliefs": state, "explanation": explanation}
    except Exception as e:
        logger.error(f"Learning API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/risk/status")
async def get_risk_status():
    try:
        from src.risk_manager import get_risk_manager
        rm = get_risk_manager()
        return {"ok": True, "risk_status": rm.get_status_report()}
    except Exception as e:
        logger.error(f"Risk Status API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.post("/api/risk/reset")
async def reset_circuit_breaker(manual: bool = True):
    try:
        from src.risk_manager import get_risk_manager
        rm = get_risk_manager()
        success = rm.black_swan_protector.reset_circuit_breaker(manual=manual)
        return {"ok": success, "message": "Circuit breaker reset" if success else "Cooldown active"}
    except Exception as e:
        logger.error(f"Risk Reset API Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/signals/history")
async def get_signals_history(limit: int = 100, result: str = None, days: int = None):
    try:
        signals = engine.get_signals_history(limit, result_filter=result, days=days)
        return {"ok": True, "data": signals, "count": len(signals)}
    except Exception as e:
        logger.error(f"Signals History API Error: {e}")
        return {"ok": False, "error": str(e), "data": []}


@app.get("/api/daily-performance")
async def get_daily_performance(days: int = 7):
    try:
        data = engine.get_daily_performance(days)
        return {"ok": True, "data": data, "days": days}
    except Exception as e:
        logger.error(f"Daily Performance API Error: {e}")
        return {"ok": False, "error": str(e), "data": []}


@app.get("/api/calendar/{year}/{month}")
async def get_calendar(year: int, month: int):
    try:
        calendar_data = engine.get_calendar(year, month)
        chart_data = {"labels": [], "pnl": [], "win_rate": []}
        if calendar_data:
            sorted_data = sorted(calendar_data, key=lambda x: x.get("scan_date", ""))
            cumulative_score = 0
            for day in sorted_data:
                date_str = day.get("scan_date", "")[5:]
                wr = day.get("win_rate", 0) or 0
                wins = day.get("wins", 0) or 0
                losses = day.get("losses", 0) or 0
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
    if engine.is_scanning():
        return {"ok": False, "error": "Scan already in progress"}
    engine.clear_cache()
    loop = asyncio.get_event_loop()
    loop.run_in_executor(_scan_executor, engine.scan)
    return {"ok": True, "message": "Cache cleared and new scan started"}


@app.get("/api/scan/single/{symbol}")
async def scan_single_coin(symbol: str):
    try:
        symbol = symbol.upper()
        if not symbol.endswith("USDT"):
            symbol += "USDT"
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(_scan_executor, engine.scan_single_symbol, symbol)
        return result
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _is_leveraged_token(symbol: str) -> bool:
    return any(s in symbol for s in ("UP", "DOWN", "BULL", "BEAR"))


@app.get("/api/volatile")
async def get_volatile_coins():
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
            anomaly_score = quote_vol / (abs(price_change) + 1)
            if anomaly_score > 1_000_000:
                anomalies.append({
                    "symbol": sym, "price": float(t["lastPrice"]),
                    "volume_24h": quote_vol, "change_24h": price_change, "score": anomaly_score
                })
        anomalies.sort(key=lambda x: x["score"], reverse=True)
        return {"ok": True, "data": anomalies[:15]}
    except Exception as e:
        logger.error(f"Volatile API Error: {e}")
        return {"ok": False, "data": []}


@app.get("/api/liquidations")
async def get_liquidations():
    try:
        if not liquidation_heatmap.heatmap_data:
            await update_liquidation_data()
        heatmap = liquidation_heatmap.calculate_heatmap()
        summary = liquidation_heatmap.get_summary()
        return {"ok": True, "summary": summary, "heatmap": heatmap.get("heatmap", []), "total_value": heatmap.get("total_value", 0), "updated_at": heatmap.get("updated_at")}
    except Exception as e:
        logger.error(f"Liquidations API Error: {e}")
        return {"ok": False, "error": str(e), "heatmap": []}


@app.get("/api/liquidations/refresh")
async def refresh_liquidations():
    try:
        await update_liquidation_data()
        heatmap = liquidation_heatmap.calculate_heatmap()
        return {"ok": True, "message": "Liquidation data refreshed", "total_value": heatmap.get("total_value", 0)}
    except Exception as e:
        logger.error(f"Refresh Liquidations Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/api/liquidations/symbol/{symbol}")
async def get_symbol_liquidations(symbol: str):
    try:
        symbol = symbol.upper().replace("USDT", "")
        levels = await liquidation_heatmap.get_liquidation_levels(symbol)
        return {"ok": True, "data": levels}
    except Exception as e:
        logger.error(f"Symbol Liquidations Error: {e}")
        return {"ok": False, "error": str(e)}


@app.get("/", response_class=FileResponse)
async def read_root():
    return "static/dashboard.html"

@app.get("/v2", response_class=FileResponse)
async def read_dashboard_v2():
    return "static/dashboard_new.html"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False, log_level="info")

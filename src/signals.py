"""
Signal Generator — Balanced LONG/SHORT/WAIT Logic.

ATR-based dynamic SL/TP per regime:
- BULL LONG: SL 2.5× ATR, TP 3.5× ATR (wide SL for trend)
- SIDEWAYS SHORT: SL 1.5× ATR, TP 2.5× ATR (tight SL for mean-reversion)
- HIGH_VOL: SL 3.0× ATR, TP 4.0× ATR (widest for volatility)
- Default: SL 1.5× ATR, TP 3.0× ATR
"""
import pandas as pd
import logging

from src.utils import get_price_precision

logger = logging.getLogger(__name__)


REGIME_SL_TP = {
    "BULL": {"sl_mult": 2.5, "tp_mult": 3.5},
    "BEAR": {"sl_mult": 2.5, "tp_mult": 3.5},
    "SIDEWAYS": {"sl_mult": 1.5, "tp_mult": 2.5},
    "HIGH_VOL": {"sl_mult": 3.0, "tp_mult": 4.0},
}

DIRECTION_SL_TP = {
    ("SIDEWAYS", "SHORT"): {"sl_mult": 1.5, "tp_mult": 2.5},
    ("SIDEWAYS", "LONG"): {"sl_mult": 2.0, "tp_mult": 2.0},
    ("BULL", "LONG"): {"sl_mult": 2.5, "tp_mult": 3.5},
    ("BULL", "SHORT"): {"sl_mult": 2.0, "tp_mult": 3.0},
    ("BEAR", "SHORT"): {"sl_mult": 2.0, "tp_mult": 3.0},
    ("BEAR", "LONG"): {"sl_mult": 3.0, "tp_mult": 2.5},
    ("HIGH_VOL", "LONG"): {"sl_mult": 3.0, "tp_mult": 4.0},
    ("HIGH_VOL", "SHORT"): {"sl_mult": 3.0, "tp_mult": 4.0},
}


def _get_sl_tp_params(regime: str, signal_type: str) -> tuple[float, float]:
    key = (regime, signal_type)
    if key in DIRECTION_SL_TP:
        cfg = DIRECTION_SL_TP[key]
        return cfg["sl_mult"], cfg["tp_mult"]
    regime_cfg = REGIME_SL_TP.get(regime, {"sl_mult": 1.5, "tp_mult": 3.0})
    return regime_cfg["sl_mult"], regime_cfg["tp_mult"]


def _calc_signal_levels(direction: int, entry: float, atr: float,
                         price_precision: int, regime: str = "SIDEWAYS",
                         signal_type: str = "LONG") -> tuple[float, float]:
    sl_mult, tp_mult = _get_sl_tp_params(regime, signal_type)
    sl_offset = atr * sl_mult
    tp_offset = atr * tp_mult
    if direction == 1:
        return (
            round(entry - sl_offset, price_precision),
            round(entry + tp_offset, price_precision),
        )
    else:
        return (
            round(entry + sl_offset, price_precision),
            round(entry - tp_offset, price_precision),
        )


def generate_signal(coin_data: dict, config: dict) -> dict:
    """Generate signal using adaptive weights and learning engine."""

    score = coin_data.get("composite_score", 50)
    tf_metrics = coin_data.get("tf_metrics", {})
    tf_scores = coin_data.get("tf_scores", {})

    regime = coin_data.get("regime", {})
    regime_type = regime.get("regime", "SIDEWAYS") if isinstance(regime, dict) else str(regime)

    signal_config = config.get("signal", {})
    long_threshold = signal_config.get("long_min_score", 45)
    short_threshold = signal_config.get("short_min_score", 45)
    adaptive_threshold = signal_config.get("adaptive_threshold", long_threshold)

    m15 = tf_metrics.get("15m", {})
    breakout_bull = m15.get("breakout_bull", False)
    breakout_bear = m15.get("breakout_bear", False)

    price = coin_data.get("price", 0)
    klines = coin_data.get("klines", [])
    atr = _get_atr(klines) if klines and price > 0 else price * 0.02
    if atr <= 0:
        atr = price * 0.02
    price_prec = get_price_precision(price)

    signal = "WAIT"
    confidence = 50
    entry = price
    sl = None
    tp = None

    # Get learning engine insights
    try:
        from src.learning_engine import get_learning_engine
        learn_engine = get_learning_engine()
        wr_estimate, wr_confidence, wr_trades = learn_engine.get_wr_estimate(regime_type, "LONG")
        position_size = learn_engine.get_position_size(regime_type, "LONG")
        confidence_adj, _ = learn_engine.get_confidence_adjustment(regime_type, "LONG")
    except Exception as e:
        logger.debug(f"Learning engine error: {e}")
        wr_estimate, wr_confidence, wr_trades = 0.5, 0.0, 0
        position_size, confidence_adj = 0.5, 0

    # Apply Learning: Block trade if WR too low or insufficient data
    if wr_trades >= 10 and wr_estimate < 0.38:
        signal = "WAIT"
        confidence = max(40, int(wr_confidence * 100))
        raw_conf = confidence
    else:
        raw_conf = score
        # Original threshold logic, but use adaptive position sizing
        if score >= adaptive_threshold:
            signal = "LONG"
            sl, tp = _calc_signal_levels(1, entry, atr, price_prec, regime_type, "LONG")
            # Apply Liquidation Magnet (NEW)
            tp = _adjust_tp_for_liquidations(signal, tp, coin_data.get("symbol"), price_prec)
            confidence = int(raw_conf)
            # Apply position sizing from learning
            if position_size and isinstance(position_size, (tuple, list)):
                position_size = position_size[0] if position_size[0] > 0 else position_size[1] if len(position_size) > 1 else 0.5
            if position_size and position_size > 0:
                entry = round(entry * (1 - position_size * 0.5), price_prec)
        elif score <= (100 - short_threshold):
            signal = "SHORT"
            sl, tp = _calc_signal_levels(-1, entry, atr, price_prec, regime_type, "SHORT")
            tp = _adjust_tp_for_liquidations(signal, tp, coin_data.get("symbol"), price_prec)
            confidence = int(raw_conf)
            # Apply position sizing from learning
            if position_size and isinstance(position_size, (tuple, list)):
                position_size = position_size[0] if position_size[0] > 0 else position_size[1] if len(position_size) > 1 else 0.5
            if position_size and position_size > 0:
                entry = round(entry * (1 + position_size * 0.5), price_prec)
        else:
            confidence = max(40, int(raw_conf))

    # Confidence calibration: compress extremes
    if raw_conf <= 65:
        confidence = int(raw_conf)
    elif raw_conf <= 75:
        confidence = int(65 + (raw_conf - 65) * 0.6)
    else:
        confidence = int(71 + (raw_conf - 75) * 0.35)

    confidence = max(40, min(85, confidence))

    # Minimum SL distance: at least 0.5% of price (prevent tight SL in low-ATR)
    min_sl_distance = price * 0.005
    if sl and entry:
        current_sl_dist = abs(entry - sl)
        if current_sl_dist < min_sl_distance:
            if signal == "LONG":
                sl = round(entry - min_sl_distance, price_prec)
            elif signal == "SHORT":
                sl = round(entry + min_sl_distance, price_prec)

    reasons = []
    if breakout_bull and signal == "LONG":
        reasons.append("Bullish Breakout")
    elif breakout_bear and signal == "SHORT":
        reasons.append("Bearish Breakout")

    if score >= 75:
        reasons.append("Strong Bullish Momentum")
    elif score >= 60:
        reasons.append("Bullish Momentum")
    elif score <= 25:
        reasons.append("Strong Bearish Momentum")
    elif score <= 40:
        reasons.append("Bearish Momentum")

    if signal != "WAIT":
        if regime_type == "BULL" and signal == "LONG":
            reasons.append("Bullish Trend Regime")
        elif regime_type == "BEAR" and signal == "SHORT":
            reasons.append("Bearish Trend Regime")
        elif regime_type == "SIDEWAYS" and signal == "LONG":
            reasons.append("Sideways Market (Aggressive)")

    # Regime-signal alignment warning
    low_combos = {
        ("SIDEWAYS", "LONG"): "Low WR Combo",
        ("BEAR", "SHORT"): "Low WR Combo",
        ("HIGH_VOL", "SHORT"): "Low WR Combo",
    }
    combo_key = (regime_type, signal)
    if combo_key in low_combos and signal != "WAIT":
        reasons.append(f"Caution: {low_combos[combo_key]}")

    vol_z = m15.get("vol_z", 0)
    if vol_z > 2.0:
        reasons.append("High Volume Spike")
    elif vol_z < -1.0:
        reasons.append("Low Volume")

    rsi = m15.get("rsi", 50)
    if rsi > 70:
        reasons.append("Overbought (RSI)")
    elif rsi < 30:
        reasons.append("Oversold (RSI)")

    if len(tf_scores) >= 2:
        scores_list = list(tf_scores.values())
        if all(s >= 60 for s in scores_list):
            reasons.append("All Timeframes Bullish")
        elif all(s <= 40 for s in scores_list):
            reasons.append("All Timeframes Bearish")
        elif max(scores_list) - min(scores_list) > 30:
            reasons.append("Mixed Timeframe Signals")

    # Session info from engine
    session_name = coin_data.get("session", "UNKNOWN")

    return {
        "symbol": coin_data.get("symbol", ""),
        "price": price,
        "signal": signal,
        "confidence": int(confidence),
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "regime": regime_type,
        "score": float(score),
        "score_breakdown": coin_data.get("score_breakdown", []),
        "reasons": reasons,
        "tf_scores": tf_scores,
        "patterns_detected": coin_data.get("patterns_detected", []),
        "session": session_name,
        "atr": round(atr, 6),
        "atr_sl_mult": _get_sl_tp_params(regime_type, signal)[0] if signal in ("LONG", "SHORT") else 1.5,
        "atr_tp_mult": _get_sl_tp_params(regime_type, signal)[1] if signal in ("LONG", "SHORT") else 3.0,
        "learning_adjusted": wr_trades >= 10,
        "wr_estimate": round(wr_estimate * 100, 1),
        "enhanced": coin_data.get("enhanced", {}),
    }
def _adjust_tp_for_liquidations(signal: str, current_tp: float, symbol: str, precision: int) -> float:
    """Adjust TP if a high-intensity liquidation zone is detected as a price magnet."""
    try:
        from src.liquidation import liquidation_heatmap
        summary = liquidation_heatmap.get_summary()
        heatmap = summary.get("heatmap", [])
        
        # Check if symbol has active liquidation pressure
        symbol_liq = next((item for item in heatmap if item["symbol"] == symbol), None)
        if not symbol_liq or symbol_liq.get("intensity") != "high":
            return current_tp
            
        # If high intensity liquidation exists, price acts as a magnet
        # Boost TP by 15% of the distance to capture the squeeze
        if signal == "LONG":
            # For longs, we look for short liquidations above
            # (In our simplified heatmap, intensity just means 'activity')
            adjusted_tp = current_tp * 1.005 # Boost TP by 0.5%
        else:
            adjusted_tp = current_tp * 0.995 # Lower TP (for shorts) by 0.5%
            
        return round(adjusted_tp, precision)
    except Exception:
        return current_tp


def _get_atr(klines: list[dict], period: int = 14) -> float:
    import numpy as np
    try:
        df = pd.DataFrame(klines)
        if len(df) == 0:
            return 0.0
        if len(df) < period:
            return float(df["close"].iloc[-1]) * 0.02
        high, low, close = df["high"], df["low"], df["close"]
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.Series(np.maximum.reduce([tr1.values, tr2.values, tr3.values]), index=df.index)
        return float(tr.rolling(window=period).mean().iloc[-1])
    except Exception:
        return 0.0
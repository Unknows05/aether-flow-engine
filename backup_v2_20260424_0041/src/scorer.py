"""
Scorer Engine — Advanced Quantitative Analysis.
Refactored for Balanced Momentum & Breakout Detection.
FIXES:
- Fixed enhanced_metrics key names (sentimentScore, compositeSignals)
- Fixed pattern detection integration
"""
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class Scorer:
    def __init__(self, config: dict):
        self.config = config
        self.tf_weights = config.get("timeframe_weights", {"15m": 0.60, "1h": 0.30, "4h": 0.10})
        self.squeeze_threshold = config.get("scan", {}).get("squeeze_threshold", 0.06)

    def score_coin(self, klines_by_tf: dict[str, list[dict]], regime: str = None,
                   adaptive_weights: dict = None, enhanced_metrics: dict = None) -> dict:
        tf_scores = {}
        tf_metrics = {}

        for tf, klines in klines_by_tf.items():
            if not klines or len(klines) < 20:
                continue
            try:
                df = pd.DataFrame(klines)
                rsi = self._calc_rsi(df, 14)
                macd_hist = self._calc_macd_histogram(df)
                vol_z = self._calc_volume_zscore(df)
                current_price = df["close"].iloc[-1]

                bb_sma = df["close"].rolling(window=20).mean()
                bb_std = df["close"].rolling(window=20).std()
                bb_upper = bb_sma + (2 * bb_std)
                bb_lower = bb_sma - (2 * bb_std)
                bb_width = (bb_upper - bb_lower) / bb_sma

                rsi_val = rsi.iloc[-1]
                rsi_score = (rsi_val - 50) * 0.8
                macd_val = macd_hist.iloc[-1]
                macd_score = (macd_val / current_price) * 8000
                vol_z_val = vol_z.iloc[-1]
                vol_score = 0
                if vol_z_val > 2.0:
                    vol_score = 8
                elif vol_z_val < -1.0:
                    vol_score = -3

                price_vs_upper = (current_price - bb_upper.iloc[-1]) / bb_std.iloc[-1] if bb_std.iloc[-1] > 0 else 0
                price_vs_lower = (current_price - bb_lower.iloc[-1]) / bb_std.iloc[-1] if bb_std.iloc[-1] > 0 else 0
                bb_width_current = bb_width.iloc[-1]
                is_squeeze = bb_width_current < self.squeeze_threshold
                breakout_bull = False
                breakout_bear = False
                if is_squeeze:
                    if current_price > bb_upper.iloc[-1]:
                        breakout_bull = True
                    elif current_price < bb_lower.iloc[-1]:
                        breakout_bear = True

                raw_score = 50 + rsi_score + macd_score + vol_score
                if breakout_bull:
                    raw_score += 15
                elif breakout_bear:
                    raw_score -= 15

                # Enhanced metrics adjustment (fixed keys)
                enhanced_adjustment = 0
                if enhanced_metrics and tf == "15m":
                    sentiment_score = enhanced_metrics.get("sentimentScore", 50)
                    sentiment = enhanced_metrics.get("sentiment", "NEUTRAL")
                    if raw_score > 60 and sentiment_score > 70:
                        enhanced_adjustment -= 5
                    elif raw_score > 60 and sentiment_score < 40:
                        enhanced_adjustment += 5
                    elif raw_score < 40 and sentiment_score < 30:
                        enhanced_adjustment += 5
                    elif raw_score < 40 and sentiment_score > 60:
                        enhanced_adjustment -= 5

                    for signal in enhanced_metrics.get("compositeSignals", []):
                        sig_type = signal.get("type")
                        sig_name = signal.get("signal", "")
                        if sig_type == "FUNDING":
                            if "EXTREME_LONG" in sig_name and raw_score > 55:
                                enhanced_adjustment -= 8
                            elif "EXTREME_SHORT" in sig_name and raw_score < 45:
                                enhanced_adjustment += 8
                        elif sig_type == "ORDER_FLOW":
                            if "HEAVY_TAKER_BUYING" in sig_name and raw_score > 55:
                                enhanced_adjustment += 3
                            elif "HEAVY_TAKER_SELLING" in sig_name and raw_score < 45:
                                enhanced_adjustment -= 3
                        elif sig_type == "LIQUIDITY":
                            if "STRONG_BID_SUPPORT" in sig_name and raw_score > 50:
                                enhanced_adjustment += 4
                            elif "STRONG_ASK_RESISTANCE" in sig_name and raw_score < 50:
                                enhanced_adjustment -= 4

                raw_score += enhanced_adjustment
                final_tf_score = max(0, min(100, raw_score))

                tf_scores[tf] = final_tf_score
                tf_metrics[tf] = {
                    "rsi": round(rsi_val, 1), "macd": round(macd_val, 4),
                    "vol_z": round(vol_z_val, 2), "bb_width": round(bb_width_current, 4),
                    "breakout_bull": breakout_bull, "breakout_bear": breakout_bear,
                    "price_vs_bb_upper": round(price_vs_upper, 2),
                    "price_vs_bb_lower": round(price_vs_lower, 2),
                    "enhanced_adjustment": enhanced_adjustment if enhanced_metrics else 0,
                }
            except Exception as e:
                logger.warning(f"Scoring error on {tf}: {e}")
                continue

        final_score = 50
        if tf_scores:
            score_15m = tf_scores.get("15m", 50)
            score_1h = tf_scores.get("1h", score_15m)
            score_4h = tf_scores.get("4h", score_1h)

            trend_alignment = 0
            if score_4h > 60 and score_15m > 60:
                trend_alignment = 10
            elif score_4h < 40 and score_15m < 40:
                trend_alignment = -10
            elif abs(score_4h - score_15m) > 30:
                trend_alignment = -5

            total_weight = 0
            weighted_sum = 0
            for tf, score in tf_scores.items():
                weight = self.tf_weights.get(tf, 0.1)
                total_weight += weight
                weighted_sum += score * weight

            if total_weight > 0:
                final_score = (weighted_sum / total_weight) + trend_alignment
                if regime and adaptive_weights:
                    regime_profile = adaptive_weights.get(regime, {})
                    if regime_profile:
                        current_wr = regime_profile.get("recent_wr", 50)
                        if current_wr > 60:
                            final_score += 3
                        elif current_wr < 45:
                            final_score -= 3

                if enhanced_metrics:
                    sentiment = enhanced_metrics.get("sentiment", "NEUTRAL")
                    sentiment_score = enhanced_metrics.get("sentimentScore", 50)
                    if sentiment == "BULLISH" and final_score < 45:
                        final_score += 5
                    elif sentiment == "BEARISH" and final_score > 55:
                        final_score -= 5
                    funding = enhanced_metrics.get("funding")
                    if funding:
                        annualized = funding.get("annualizedPct", 0)
                        if annualized > 40 and final_score > 55:
                            final_score -= 4
                        elif annualized < -40 and final_score < 45:
                            final_score += 4

                final_score = max(0, min(100, final_score))
            else:
                final_score = 50

        return {
            "composite_score": round(final_score, 1),
            "tf_scores": tf_scores,
            "tf_metrics": tf_metrics,
            "enhanced_metrics": enhanced_metrics,
        }

    def _calc_rsi(self, df: pd.DataFrame, period: int) -> pd.Series:
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-10)
        return 100 - (100 / (1 + rs))

    def _calc_macd_histogram(self, df: pd.DataFrame) -> pd.Series:
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        return macd - signal

    def _calc_volume_zscore(self, df: pd.DataFrame) -> pd.Series:
        vol_mean = df["volume"].rolling(window=20).mean()
        vol_std = df["volume"].rolling(window=20).std()
        return (df["volume"] - vol_mean) / (vol_std + 1e-10)

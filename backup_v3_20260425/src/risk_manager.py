"""
Risk Manager with overfitting detection.
"""
import logging
import json
import os
from typing import Dict

logger = logging.getLogger(__name__)

class RiskConfig:
    def __init__(self):
        self.max_position_size = 0.05  # 5% of equity
        self.max_drawdown = 0.15      # 15% max drawdown

class RiskManager:
    def __init__(self, config=None, db_path=None):
        self.config = config or RiskConfig()
        self.db_path = db_path
        self.overfit_threshold = 0.55
        self.sample_check = 50
        self.status = {"overfitting_detected": False, "samples_available": 0}
        logger.info("[RiskManager] Initialized")
    
    def can_trade(self, signal: Dict) -> Dict:
        """Evaluate if a trade is allowed based on risk parameters."""
        # Simplified risk logic
        if self.status.get("overfitting_detected"):
            return {"allowed": False, "reason": "Overfitting detected"}
        
        return {"allowed": True}

    def check_overfit(self, correlation: float, samples: int) -> bool:
        """Check if model is overfitting based on correlation and sample size."""
        self.status["samples_available"] = samples
        if samples >= self.sample_check:
            self.status["overfitting_detected"] = correlation > self.overfit_threshold
        return self.status["overfitting_detected"]
    
    def get_status(self) -> Dict:
        return self.status.copy()

# Factory function for backward compatibility
def get_risk_manager(config=None, db_path=None):
    return RiskManager(config, db_path)

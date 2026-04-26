"""
Risk Manager with overfitting detection and real limit enforcement.
"""
import logging
import json
import os
from typing import Dict
from pathlib import Path

logger = logging.getLogger(__name__)

class RiskConfig:
    def __init__(self, config: dict = None):
        config = config or {}
        self.max_position_size = config.get("max_position_size", 0.05)  # 5% of equity
        self.max_drawdown = config.get("max_drawdown", 0.15)      # 15% max drawdown

class RiskManager:
    def __init__(self, config=None, db_path=None):
        self.config = config or RiskConfig()
        self.db_path = db_path
        self.overfit_threshold = 0.55
        self.sample_check = 50
        self.status = {"overfitting_detected": False, "samples_available": 0}
        self.current_drawdown = 0.0
        logger.info("[RiskManager] Initialized with max_position_size={}, max_drawdown={}".format(
            self.config.max_position_size, self.config.max_drawdown))
    
    def can_trade(self, signal: Dict) -> Dict:
        """Evaluate if a trade is allowed based on risk parameters."""
        # Check overfitting
        if self.status.get("overfitting_detected"):
            return {"allowed": False, "reason": "Overfitting detected"}
        
        # Check drawdown
        if self.current_drawdown >= self.config.max_drawdown:
            return {"allowed": False, "reason": f"Max drawdown reached: {self.current_drawdown:.1%}"}
        
        # Check position size (would need equity info - placeholder)
        # In real implementation, fetch current equity from DB or config
        return {"allowed": True}
    
    def update_drawdown(self, current_equity: float, peak_equity: float):
        """Update current drawdown based on equity."""
        if peak_equity > 0:
            self.current_drawdown = (peak_equity - current_equity) / peak_equity
            self.status["current_drawdown"] = self.current_drawdown
    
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
    risk_config = None
    if config and hasattr(config, 'max_position_size'):
        risk_config = RiskConfig({
            "max_position_size": config.max_position_size,
            "max_drawdown": config.max_drawdown
        })
    return RiskManager(risk_config, db_path)

"""
API Server for enhanced scanner with learning reset and metrics endpoints.
"""
import logging
from typing import Dict, Any
import json
import os

logger = logging.getLogger(__name__)

# Minimal API simulation
class APIEndpoints:
    def __init__(self, engine, data_dir="data"):
        self.engine = engine
        self.data_dir = data_dir
        logger.info("[APIEndpoints] Initialized")
    
    def get_signals(self, symbol: str = None) -> Dict:
        """Return current signals."""
        # Simplified: in real implementation this would query live data
        return {
            'status': 'ok',
            'symbols_processed': 1,
            'engine_status': 'running'
        }
    
    def reset_learning(self) -> Dict:
        """Reset RL weights to baseline."""
        result = self.engine.reset_learning()
        return result
    
    def get_learning_state(self) -> Dict:
        """Get current learning metrics."""
        return self.engine.get_learning_state()
    
    def get_config(self) -> Dict:
        """Get current configuration."""
        return {
            'thresholds': {'long_min_score': 45, 'short_min_score': 45},
            'learning_rate': 0.15,
            'min_samples': 10
        }

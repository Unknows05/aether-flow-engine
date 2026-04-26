"""
Adaptive Reinforcement Learning for weight tuning and regime detection.
Runs in background to update weights based on performance.
"""
import logging
import json
import os
from datetime import datetime, timedelta
from typing import Dict, Any

logger = logging.getLogger(__name__)

class AdaptiveRL:
    def __init__(self, data_dir="data", config=None):
        self.data_dir = data_dir
        self.config = config or {}
        self.weights_file = os.path.join(data_dir, "adaptive_weights.json")
        self.learning_rate = 0.15  # Increased from 0.05
        self.min_samples = 10      # Increased from 20
        self.weights = self._load_or_init_weights()
        self.learning_metrics = []
        logger.info("[AdaptiveRL] Initialized")
    
    def _load_or_init_weights(self) -> Dict[str, float]:
        try:
            if os.path.exists(self.weights_file):
                with open(self.weights_file) as f:
                    data = json.load(f)
                if 'weights' in data:
                    return data['weights']
        except Exception as e:
            logger.debug(f"RL weight load error: {e}")
        return {
            'momentum': 0.20,
            'mean_reversion': 0.20,
            'volume': 0.15,
            'orderflow': 0.15,
            'funding': 0.15,
            'breakout': 0.15,
        }
    
    def save_weights(self):
        os.makedirs(self.data_dir, exist_ok=True)
        with open(self.weights_file, 'w') as f:
            json.dump({'weights': self.weights, 'updated': str(datetime.now())}, f)
    
    def update(self, reward: float, features: Dict, action: Dict):
        """Update weights based on realized reward (profit/loss)."""
        # Simple gradient ascent: w += lr * reward * feature
        for key in self.weights:
            fval = features.get(key, 0)
            self.weights[key] = max(0.01, self.weights[key] + self.learning_rate * reward * fval)
        # Renormalize
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}
        self.save_weights()
        
        self.learning_metrics.append({
            'timestamp': str(datetime.now()),
            'reward': reward,
            'weights': self.weights.copy()
        })
        logger.debug(f"[AdaptiveRL] Updated weights: {self.weights}")
    
    def update_weights(self):
        """Periodic maintenance update (placeholder for now)."""
        self.save_weights()
        logger.info("[AdaptiveRL] Periodic weight preservation completed")

    def get_weights(self) -> Dict[str, float]:
        return self.weights.copy()
    
    def get_metrics(self) -> Dict[str, Any]:
        if not self.learning_metrics:
            return {}
        recent = self.learning_metrics[-100:]
        avg_reward = sum(m['reward'] for m in recent) / len(recent)
        return {
            'avg_reward_last100': round(avg_reward, 4),
            'total_updates': len(self.learning_metrics),
            'current_weights': self.weights
        }

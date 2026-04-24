"""
Vector Alpha Module — GPU-accelerated matrix calculations.
(Updated v2.1 - Hardware Ready)
"""
import numpy as np
try:
    import cupy as cp
    HAS_GPU = True
except ImportError:
    HAS_GPU = False
    cp = np # Fallback to numpy

def vectorized_rsi(prices, period=14):
    """
    Calculate RSI for multiple coins in parallel.
    prices: (n_coins, n_periods) array
    """
    xp = cp if HAS_GPU else np
    
    deltas = xp.diff(prices, axis=1)
    gain = xp.where(deltas > 0, deltas, 0)
    loss = xp.where(deltas < 0, -deltas, 0)
    
    avg_gain = xp.mean(gain[:, :period], axis=1)
    avg_loss = xp.mean(loss[:, :period], axis=1)
    
    # Simple moving average for RSI foundation
    # For HFT, we use exponential or simple depending on config
    rs = avg_gain / (avg_loss + 1e-10)
    rsi = 100 - (100 / (1 + rs))
    
    return rsi

def vectorized_zscore(prices, window=20):
    """
    Calculate Z-Score of price relative to its moving average.
    prices: (n_coins, n_periods) array
    """
    xp = cp if HAS_GPU else np
    
    ma = xp.mean(prices[:, -window:], axis=1)
    std = xp.std(prices[:, -window:], axis=1)
    
    z_score = (prices[:, -1] - ma) / (std + 1e-10)
    return z_score

class VectorAlphaEngine:
    def __init__(self, n_coins: int):
        self.n_coins = n_coins
        self.xp = cp if HAS_GPU else np
        
    def process_batch(self, price_matrix: np.ndarray):
        """
        Process indicators for all coins in one GPU call.
        price_matrix: (n_coins, lookback)
        """
        if HAS_GPU:
            price_matrix = cp.array(price_matrix)
            
        rsi = vectorized_rsi(price_matrix)
        zscore = vectorized_zscore(price_matrix)
        
        # Move back to CPU if needed
        if HAS_GPU:
            return cp.asnumpy(rsi), cp.asnumpy(zscore)
        return rsi, zscore

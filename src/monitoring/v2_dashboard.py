"""
Monitoring Dashboard v2 - Real-time signal monitoring.
"""
import logging
import json
import os
from typing import Dict, List

logger = logging.getLogger(__name__)

class DashboardV2:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        # Use project root path consistent with engine
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.engine_log = os.path.join(project_root, "data", "api.log")
        logger.info(f"[DashboardV2] Initialized, reading from: {self.engine_log}")
    
    def get_active_signals(self) -> Dict:
        """Parse engine log for active signals."""
        signals: List[Dict] = []
        try:
            if os.path.exists(self.engine_log):
                with open(self.engine_log, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            entry = json.loads(line)
                            if entry.get('score', 0) > 45:
                                signals.append(entry)
                                logger.debug(f"[Dashboard] Signal found: {entry.get('symbol')} score={entry.get('score')}")
                        except json.JSONDecodeError as e:
                            logger.debug(f"[Dashboard] JSON decode error: {e} | line: {line[:100]}")
                        except Exception as e:
                            logger.debug(f"[Dashboard] Parse error: {e}")
            else:
                logger.debug(f"[Dashboard] Log file not found: {self.engine_log}")
        except Exception as e:
            logger.error(f"[Dashboard] Read error: {e}")
        
        return {
            'active_signals': len(signals),
            'recent_signals': signals[-10:],
            'status': 'running'
        }

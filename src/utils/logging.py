import logging
import sys
import json
import time
from typing import Any, Dict

class StructuredLogger:
    def __init__(self, name: str = "recsys_platform"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            formatter = logging.Formatter('%(message)s')
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    def _log(self, level: str, message: str, extra: Dict[str, Any] = None):
        log_data = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "level": level,
            "message": message,
        }
        if extra:
            log_data.update(extra)
        
        self.logger.info(json.dumps(log_data))

    def info(self, message: str, extra: Dict[str, Any] = None):
        self._log("INFO", message, extra)

    def warning(self, message: str, extra: Dict[str, Any] = None):
        self._log("WARNING", message, extra)

    def error(self, message: str, extra: Dict[str, Any] = None):
        self._log("ERROR", message, extra)

# Global logger instance
logger = StructuredLogger()

import logging
import sys

def setup_logger(name: str = "physics_app", level: int = logging.INFO) -> logging.Logger:
    """Configures and returns a centralized logger with standard formatting."""
    logger = logging.getLogger(name)
    
    # Only configure if no handlers exist to avoid duplicate logs
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler(sys.stdout)
        
        # Format: [Time] [Level] [LoggerName] - Message
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)-7s] [%(name)s] - %(message)s",
            datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        
    return logger

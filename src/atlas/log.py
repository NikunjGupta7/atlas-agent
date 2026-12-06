import logging

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO") -> None:
    """Configure logging once, at program start."""
    logging.basicConfig(level=level, format=LOG_FORMAT, datefmt="%H:%M:%S")

    # These libraries log every HTTP request at INFO level. Only show their warnings.
    for noisy in ("httpx", "httpx2", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

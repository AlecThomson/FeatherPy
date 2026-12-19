"""FeatherPy logging module.

The library only creates the ``featherpy`` logger. Applications (including the
command line tools) decide where its messages go, with :func:`setup_logging`.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("featherpy")
logger.addHandler(logging.NullHandler())

LOG_FORMAT = "[%(threadName)s] %(asctime)s.%(msecs)03d %(levelname)s %(module)s - %(funcName)s: %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging(level: int = logging.INFO) -> None:
    """Send featherpy log messages (and Python warnings) to stderr.

    Safe to call more than once.

    Args:
        level (int, optional): Logging level. Defaults to logging.INFO.
    """
    logging.captureWarnings(True)
    logger.setLevel(level)
    if not any(h.get_name() == "featherpy" for h in logger.handlers):
        handler = logging.StreamHandler()
        handler.set_name("featherpy")
        handler.setFormatter(logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT))
        logger.addHandler(handler)

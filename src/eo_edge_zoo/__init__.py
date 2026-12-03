"""eo-edge-zoo: benchmark EO tasks x backbones x training recipes on comparable accuracy and edge metrics."""
import logging
import sys

logging.getLogger(__name__).addHandler(logging.NullHandler())  # library default: silent unless configured


class _StdoutHandler(logging.StreamHandler):
    """Always writes to the current sys.stdout, because Jupyter and pytest replace it after handlers are created."""

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _):
        pass


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Send eo_edge_zoo.* log records to stdout as bare messages (for CLI entry points and notebooks). Idempotent."""
    logger = logging.getLogger(__name__)
    if not any(isinstance(handler, _StdoutHandler) for handler in logger.handlers):
        handler = _StdoutHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False  # skip root handlers (e.g. Lightning, basicConfig), which would print each line twice
    return logger

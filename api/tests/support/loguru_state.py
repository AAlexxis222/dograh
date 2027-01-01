"""loguru's process-wide patcher and extras, put back after a test that configures them."""

import contextlib

from loguru import logger


@contextlib.contextmanager
def loguru_configuration_restored():
    """logger.configure inside the block does not outlive it (loguru has no public way to read either value)."""
    core = logger._core
    saved_patcher, saved_extra = core.patcher, dict(core.extra)
    try:
        yield
    finally:
        core.patcher = saved_patcher
        core.extra.clear()
        core.extra.update(saved_extra)

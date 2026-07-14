"""
Central logging for khimsim.

The library follows the standard "library logging" convention: it attaches a
NullHandler to the package root and emits NOTHING until an application (or the
convenience helpers below) turns it on. Loggers are namespaced by subsystem
under `khimsim.*`, so debugging can be switched on or off per part of the
library:

    import khimsim
    khimsim.enable_logging("DEBUG")                # everything
    khimsim.enable_logging("DEBUG", "simulator")   # just the run/region loop
    khimsim.set_log_level("INFO", "fmu")           # FMU lifecycle at INFO
    khimsim.disable_logging("scheduler")           # mute the clock scheduler
    khimsim.disable_logging()                       # mute the whole library

Performance: logging lives only on cold/warm paths -- run/compile dispatch,
region boundaries, event handling, solver-call boundaries, FMU lifecycle,
analysis iterations. The hot inner paths (`_compute_outputs`, `derivative`,
per-block evaluation, per-solver-step) carry NO logging, so a disabled logger
never appears there. Where a message is emitted, it uses lazy %-formatting
(the message is only rendered when the level is enabled), and any expensive
detail is guarded by `logger.isEnabledFor(...)`.
"""
import logging
import sys

__all__ = [
    "get_logger", "enable_logging", "disable_logging", "set_log_level",
    "SUBSYSTEMS",
]

PACKAGE = "khimsim"

#: named subsystem loggers (khimsim.<name>), for discoverability
SUBSYSTEMS = (
    "system",      # wiring, compile, algebraic-loop condensation
    "simulator",   # run() dispatch, region loop, recording
    "scheduler",   # clocks, tick merging, region boundaries
    "solver",      # ODE backend calls, event location
    "events",      # zero-crossing detection / handler firing
    "fmu",         # FMU instantiate / step / event protocol
    "analysis",    # trim / linearize / sensitivity
    "gemini",      # the Gemini simulator variant
)

_root = logging.getLogger(PACKAGE)
_root.addHandler(logging.NullHandler())   # silent by default (library default)

_console_handler = None                    # attached lazily by enable_logging


def get_logger(subsystem=None):
    """Return the package logger, or the child `khimsim.<subsystem>`.

    Modules call this once at import time, e.g.
        from ._logging import get_logger
        log = get_logger("simulator")
    """
    if subsystem is None:
        return _root
    return logging.getLogger(f"{PACKAGE}.{subsystem}")


def _coerce_level(level):
    if isinstance(level, str):
        resolved = logging.getLevelName(level.upper())
        if not isinstance(resolved, int):
            raise ValueError(f"unknown log level {level!r}")
        return resolved
    return int(level)


def set_log_level(level, subsystem=None):
    """Set the logging level for the whole library or one subsystem WITHOUT
    touching handlers -- use this when the application configures its own
    logging handlers and only wants khimsim's verbosity changed.

    level     : int, or a name like "DEBUG" / "INFO" / "WARNING"
    subsystem : None (whole library) or one of SUBSYSTEMS (any `khimsim.*`
                child name is accepted)
    """
    get_logger(subsystem).setLevel(_coerce_level(level))


def enable_logging(level="DEBUG", subsystem=None, *, stream=None, fmt=None,
                   datefmt=None):
    """Turn khimsim logging ON with a self-contained console handler.

    Attaches a StreamHandler to the package root once (default: stderr) and
    routes khimsim's records solely through it (propagation to the root
    logger is disabled, so this never double-prints alongside a script's
    logging.basicConfig). Then raises the level of the whole library, or of
    a single subsystem when `subsystem` is given.

    For integration with an application's own handlers, prefer set_log_level.
    """
    global _console_handler
    if _console_handler is None:
        _console_handler = logging.StreamHandler(stream or sys.stderr)
        _console_handler.setLevel(logging.NOTSET)      # loggers do the gating
        _console_handler.setFormatter(logging.Formatter(
            fmt or "%(levelname)-7s %(name)s: %(message)s", datefmt=datefmt))
        _root.addHandler(_console_handler)
        _root.propagate = False                        # sole sink -> no dupes
    set_log_level(level, subsystem)
    return get_logger(subsystem)


def disable_logging(subsystem=None):
    """Silence khimsim logging (whole library or one subsystem) by raising
    its level above CRITICAL. Handlers are left in place, so a later
    enable_logging / set_log_level re-enables instantly."""
    get_logger(subsystem).setLevel(logging.CRITICAL + 1)

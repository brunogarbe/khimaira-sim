# ruff: noqa: F401, F403
# from .version import __version__


from ._logging import (
    get_logger,
    enable_logging,
    disable_logging,
    set_log_level,
    SUBSYSTEMS,
)
from .core import *
from .sources import *
from .math import *
from .continuous import *
from .discrete import *
from .discontinuities import *
from .table import *
from .fmu import *
from .simulator_claude import *
from .control import *
from .robotics import *
from .aerospace import *
from .chemistry import *
from .dsp import *
from .radar import *
from .comm import *
from .gemini import *
from .analysis import *
from .distributed import *


def hello() -> str:
    return "Hello from khimsim!"

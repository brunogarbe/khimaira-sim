#from .version import __version__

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

def hello() -> str:
    return "Hello from khimsim!"

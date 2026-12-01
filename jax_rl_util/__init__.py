import os
import sys

# Headless Linux (e.g. SLURM nodes): MuJoCo's default GLFW needs an X display.
# Must be set before mujoco is first imported (brax imports it).
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

from . import envs
from . import util
from . import optimizers
from . import td_lambda

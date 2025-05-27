# Works but have to manually go to http://localhost:52000/?53000

import swift
import roboticstoolbox as rtb
import spatialmath as sm
import numpy as np

env = swift.Swift()
env.launch(realtime=True)

from test_robot import UR10
from amiga import AMIGA

# panda = rtb.models.Panda()
robot = UR10()
# robot = AMIGA()

robot.q = robot.qr

arrived = False
env.add(robot)

env.hold()
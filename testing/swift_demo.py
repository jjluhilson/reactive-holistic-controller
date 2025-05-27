# Works but have to manually go to http://localhost:52000/?53000

import swift
import roboticstoolbox as rtb
import spatialmath as sm
import numpy as np

env = swift.Swift()
env.launch(realtime=True)

from amiga import AMIGA

# panda = rtb.models.Panda()
robot = AMIGA()

robot.q = robot.qr

# print(robot)
# robot.plot(q = robot.qr)

Te = robot.fkine(robot.qr)  # forward kinematics
# print(Te)
# robot.plot(q = robot.qr)

# env.hold()


# print(robot)



# robot.q = robot.qr

Tep = robot.fkine(robot.q) * sm.SE3.Trans(0.2, 0.2, 0.45)
# # Tep = sm.SE3.Trans(0.6, 0.6, 0.45)  * sm.SE3.OA([0, 1, 0], [0, 0, -1])
# Tep = sm.SE3.Trans(0, 0, 0.45)  * sm.SE3.OA([np.pi, 0, 0], [0, 0, np.pi/2])
# Tep = sm.SE3.Trans(0.2565, -1.184, 0.3116) * sm.SE3.OA([0, 0, 1], [1, 0.0002963, 0])
# Tep = sm.SE3.Trans(0.2, -0.9, 0.3116)
# Tep = sm.SE3.Trans(0.2565, -1.184, 0.3116)
# print(Tep)


# Tep = robot.fkine(robot.q) * sm.SE3.Trans(0, 0, 0)
# Tep = robot.fkine(robot.q)
# print(robot.fkine(robot.q))
# print(sm.SE3.Trans(0.2, 0.2, 0.45))

arrived = False
env.add(robot)

print(robot.jacobm(start=robot.links[15]))

dt = 0.05

while not arrived:

    v, arrived = rtb.p_servo(robot.fkine(robot.q), Tep, 1) # v is scaled error term
    # print("V; ", v)
    # print("arrived: ", arrived)
    # print("test: ", robot.q[10:16])
    # print("Test: ", robot.jacobe(robot.q[10:16]))
    # print("test: ", np.linalg.pinv(robot.jacobe(robot.q[10:16])) @ v)
    # print("q: ", robot.q)
    
    calc = np.linalg.pinv(robot.jacobe(robot.q)) @ v
    # print("ahh: ", calc)
    # robot.qd = np.concatenate((np.zeros(10, dtype=calc.dtype), calc)) # straight line motion
    robot.qd = calc
    env.step(dt)
    
Te = robot.fkine(robot.q)
print("Ended at: ", Te)

env.hold()
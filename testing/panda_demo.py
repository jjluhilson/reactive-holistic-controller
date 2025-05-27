# Required numpy 1.26.4 and matplotlib 3.7, qpsolvers<4.4
# %matplotlib Qt
import roboticstoolbox as rtb

# import matplotlib
# print("version: ", matplotlib.__version__)

robot = rtb.models.Panda()
print(robot)

Te = robot.fkine(robot.qr)  # forward kinematics
print(Te)

from spatialmath import SE3

Tep = SE3.Trans(0.6, -0.3, 0.1) * SE3.OA([0, 1, 0], [0, 0, -1])
sol = robot.ik_LM(Tep)         # solve IK
print(sol)

q_pickup = sol[0]
print(robot.fkine(q_pickup))    # FK shows that desired end-effector pose was achieved

qt = rtb.jtraj(robot.qr, q_pickup, 50)
robot.plot(qt.q, backend='pyplot', movie='panda1.gif')

robot.plot(qt.q)
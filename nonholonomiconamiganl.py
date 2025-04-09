import swift
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
from scipy.optimize import minimize, LinearConstraint, NonlinearConstraint, Bounds
import numpy as np
import math
from pathlib import Path

from amiga import AMIGA

entering = True
def step_robot(r: rtb.ERobot, Tep, prev_x):

    wTe = r.fkine(r.q)

    eTep = np.linalg.inv(wTe) @ Tep

    # Spatial error
    et = np.sum(np.abs(eTep[:3, -1]))

    # Gain term (lambda) for control minimisation
    Y = 0.05

    # Quadratic component of objective function
    Q = np.eye(r.n + 6)

    # Joint velocity component of Q - favour mobile base DOF when far, and arm when closer
    Q[: r.n, : r.n] *= Y
    Q[:2, :2] *= 1.0 / et, # slow the base the closer we get to the target

    # Slack component of Q
    Q[r.n :, r.n :] = (1.0 / et) * np.eye(6)

    v, _ = rtb.p_servo(wTe, Tep, 1.5)

    v[3:] *= 1.3

    # The equality contraints - ensure the end effector is moving in the correct path
    Aeq = np.c_[r.jacobe(r.q), np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
    beq = v.reshape((6,))
    
    current_yaw = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]

    # The inequality constraints for joint limit avoidance
    Ain = np.zeros((r.n + 6, r.n + 6))
    bin = np.zeros(r.n + 6)

    # The minimum angle (in radians) in which the joint is allowed to approach
    # to its limit
    ps = 0.1

    # The influence angle (in radians) in which the velocity damper
    # becomes active
    pi = 0.9
    
    # Form the joint limit velocity damper
    Ain[: r.n, : r.n], bin[: r.n] = r.joint_velocity_damper(ps, pi, r.n)
        

    # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
    c = np.concatenate(
        (np.zeros(2), -r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)), np.zeros(6))
    )

    # Get base to face end-effector - changes rotational movement of the base to correct orientation
    kε = 0.5
    bTe = r.fkine(r.q, include_base=False).A
    θε = math.atan2(bTe[1, -1], bTe[0, -1])
    ε = kε * θε
    c[0] = -ε

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[: r.n], 10 * np.ones(6)]    

    # Objective function
    def objective(x):
        return 0.5 * np.dot(x, Q @ x) + np.dot(c, x)

    # Gradient of the objective
    def objective_grad(x):
        return Q @ x + c
    
    yaw_region = 0.3
    
    def next_orientation(x):
        if ((entering and abs(current_yaw) < yaw_region) or (not entering and abs(current_yaw < yaw_region*2))):
            return np.concatenate((sm.base.tr2rpy(r.fkine(r.q + x[:r.n] * dt).A)[0:2], [sm.base.tr2rpy(r.fkine(r.q + x[:r.n] * dt, include_base=False).A)[2]]))
        else:
            return np.concatenate((sm.base.tr2rpy(r.fkine(r.q + x[:r.n] * dt).A)[0:2], [0]))
    
    linear_constraint_eq = LinearConstraint(Aeq, beq, beq)
    linear_constraint_ineq = LinearConstraint(Ain, -np.inf, bin)
    nonlinear_constraint_eq = NonlinearConstraint(next_orientation, [0.7, -0.2, -yaw_region], [0.8, 0.2, yaw_region])
    bounds = Bounds(lb, ub)
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)    
    x0 = prev_x
    result = minimize(objective, x0, method='SLSQP',
                  jac=objective_grad,
                  constraints=[linear_constraint_eq, linear_constraint_ineq, nonlinear_constraint_eq],
                  bounds=bounds)
    
    qd = result.x
    qd = qd[: r.n] # extract the joint velocities (remove slack variables)
    

    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4

    if et < 0.02:
        return True, qd, result.x
    else:
        return False, qd, result.x


env = swift.Swift()
# env.launch(realtime=True, headless=True)
# env.launch(realtime=True)
env.launch()

ax_goal = sg.Axes(0.1)
env.add(ax_goal)

robot = AMIGA()
robot.q = robot.qr
env.add(robot, robot_alpha=0.5, collision_alpha=0.5)
# env.add(robot)

print(robot)

arrived = False
dt = 0.025

# Behind
env.set_camera_pose([-2, 3, 0.7], [-2, 0.0, 0.5])
wTep = robot.fkine(robot.q) * sm.SE3.Rz(np.pi)
wTep.A[:3, :3] = np.diag([-1, 1, -1])
wTep.A[0, -1] -= 4.0
wTep.A[2, -1] -= 0.25
wTep = wTep * sm.SE3.Rx(-np.pi/2 - 0.7361725877128066)
ax_goal.T = wTep
env.step()

# Make the target move, set its velocity
# ax_goal.v = np.array([0.0, 0.05, 0.01, 0.0, 0.0, 0.0])
# ax_goal.v = np.array([0.0, -0.187, 0.0, 0.0, 0.0, 0.0])


file_path = Path().absolute()
# upper arm
upper_arm = sg.Mesh(
    filename= str(file_path / "amiga_description/universal_robot/ur_description/meshes/ur10e/collision/upperarm.stl"),
    color=[34, 143, 201],
    pose = robot.fkine(robot._q, end=robot.links[19]).A * sm.SE3.Rx(np.pi/2) * sm.SE3.Ry(-np.pi/2) * sm.SE3.Ty(0.1762)
)
# camera
zed2 = sg.Cuboid(
    scale=[0.18, 0.05, 0.21],
    color=[34, 143, 201],
    pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0,0,0.05625) * sm.SE3.Ry(0.025)
)
# gripper
gripper = sg.Cuboid(
    scale=[0.24, 0.25, 0.15], 
    color=[255, 143, 78],
    pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0, -0.12, 0.0105)
)
# base
main_base = sg.Cuboid(
    scale=[0.66, 0.285, 0.5], 
    color=[100, 255, 78],
    pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(0,0,0.08)
)
# lower base
lower_base = sg.Cuboid(
    scale=[0.95, 0.55, 0.4], 
    color=[100, 176, 139],
    pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(-0.03,0,0.02)
)

prev_x = np.zeros(14)

old_target = ax_goal.T
counter = False
while not False:
    arrived, robot.qd, prev_x = step_robot(robot,ax_goal.T,prev_x)
    
    env.step(dt)
    # print("t: ", env.sim_time, "qd: ", robot.qd, "\n")
    
    # Reset bases
    base_new = robot.fkine(robot._q, start=robot.links[14], end=robot.links[15])
    robot._T = base_new.A
    robot.q[:2] = 0
    
    # update transform of objects for collision detections    
    upper_arm.T = robot.fkine(robot._q, end=robot.links[19]).A * sm.SE3.Rx(np.pi/2) * sm.SE3.Ry(-np.pi/2) * sm.SE3.Ty(0.1762)
    zed2.T = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0,0,0.05625) * sm.SE3.Ry(0.025)
    gripper.T = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0, -0.12, 0.0105)
    main_base.T = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(0,0,0.08)
    lower_base.T = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(-0.03,0,0.02)
    
    # perform collision detection
    iscollision = robot.links[21].iscollided(upper_arm) or robot.links[22].iscollided(upper_arm) # wrist links with upper arm
    if (iscollision):
        print("wrist with upper arm")
        
    iscollision |= upper_arm.iscollided(zed2) or upper_arm.iscollided(gripper) # gripper / camera with upper arm
    if (iscollision):
        print("gripper/camera with upper arm")
        
    iscollision |= robot.links[20].iscollided(zed2) or robot.links[20].iscollided(gripper) # gripper / camera with forearm
    if (iscollision):
        print("gripper / camera with forearm")
        
    iscollision |= upper_arm.iscollided(main_base) or upper_arm.iscollided(lower_base) or robot.links[20].iscollided(main_base) or robot.links[20].iscollided(lower_base) or zed2.iscollided(main_base) or zed2.iscollided(lower_base) or gripper.iscollided(main_base) or gripper.iscollided(lower_base) # base with other links
    
    if (iscollision):
        print("base")
        env.add(upper_arm)
        env.add(zed2)
        env.add(gripper)
        env.add(main_base)
        env.add(lower_base)
        break
    
    # print(ax_goal.T)
    # theta = np.arctan2(ax_goal.T[1,-1], ax_goal.T[0,-1])
    # # print("theta: ", theta)
    # vx = -0.5 * np.sin(theta)
    # vy = 0.5 * np.cos(theta)
    # ax_goal.v = np.array([vx, vy, 0.0, 0.0, 0.0, 0.0])
    
    old_tpos = ax_goal.T[0:3,-1]
    
    old_pos = robot.fkine(robot._q, end=robot.links[23]).A[0:3,-1]
    
    old_base_pos = robot.fkine(robot._q, end=robot.links[14]).A[0:3,-1]
    
    # only update this after a change in position of the target
    if any(old_tpos != old_target[0:3,-1]):
        d = old_tpos - old_pos
        d1 = old_tpos - old_base_pos
        new_roll = sm.base.tr2rpy(ax_goal.T)[0]
        new_pitch = np.arctan2(-d[2], np.sqrt(d[0]**2 + d[1]**2))
        new_yaw = np.arctan2(d1[1], d1[0])
        # new_yaw = np.arctan2(d[1], d[0])

        new_T = sm.base.rpy2tr(new_roll, new_pitch, new_yaw)
        new_T[0:3,-1] = old_tpos
        ax_goal.T = new_T
        
        old_target = ax_goal.T
        

    
    # if (arrived):
    #     tmp = ax_goal.T
    #     tmp[0:2, 3] *= -1
    #     ax_goal.T = tmp
    
    if (arrived):
        tmp = ax_goal.T
        tmp[0:3, 3] = np.concatenate((np.random.uniform(-3, 3, size=2),
                                      np.random.uniform(0, 1.6, size=1)))
        ax_goal.T = tmp
        
    # if (arrived):
    #     tmp = ax_goal.T
    #     tmp[0, 3] += 0.7
    #     # tmp[2, 3] -= 0.2
    #     if counter:
    #         tmp[1, 3] += 1.8
    #     else:
    #         tmp[1, 3] -= 1.2
    #     ax_goal.T = tmp
    #     counter = not counter

env.hold()
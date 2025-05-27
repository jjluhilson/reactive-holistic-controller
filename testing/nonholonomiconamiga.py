import swift
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
import qpsolvers as qp
import quadprog
import numpy as np
import math
from pathlib import Path
from scipy.optimize import linprog
import cvxpy as cp

import threading
import time

from amiga import AMIGA

move = False

constraints = [0.6, 0.9, -0.2, 0.2, 0.3] # roll, pitch, yaw



def step_robot_physical(r: rtb.ERobot, Tep, dt):
    global constraints
    wTe = r.fkine(r.q)

    eTep = np.linalg.inv(wTe) @ Tep

    # Spatial error
    et = np.sum(np.abs(eTep[:3, -1]))
    # et = np.sum(np.abs(eTeplin[:3, -1]))

    # Gain term (lambda) for control minimisation
    Y = 0.01

    # Quadratic component of objective function
    Q = np.eye(r.n + 6)

    # Joint velocity component of Q - favour mobile base DOF when far, and arm when closer
    Q[: r.n, : r.n] *= Y
    # if (et > 0.05):
    #     Q[:2, :2] *= 1.0 / (et - 0.05) # slow the base the closer`` we get to the target
    # else:
    #     Q[:2, :2] *= 1.0 / et + 1e6
    Q[:2, :2] *= 300.0 / et

    # Slack component of Q
    Q[r.n :, r.n :] = (1.0 / et) * np.eye(6)

    v, _ = rtb.p_servo(wTe, Tep, 1.5)

    v[3:] *= 1.3 # emphasise angular error

    # The equality contraints - ensure the end effector is moving in the correct path
    Aeq = np.c_[r.jacobe(r.q), np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
    beq = v.reshape((6,))
    
    # print(r.jacobe(r.q), "\n\n")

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
    
    current_orientation = sm.base.tr2rpy(r.fkine(r.q).A)
    current_yaw_relative = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]
    
    # upper bound inequality constraints on end-effector orientation
    Ain2 = np.zeros((6, r.n + 6))
    bin2 = np.full(6, np.inf)
    
    Ain2[: r.n, : r.n] = r.jacobe(r.q)
    
    yaw_region = constraints[4]
    bin2[3] = (constraints[1] - current_orientation[0])/dt
    bin2[4] = (constraints[3] - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        bin2[5] = (yaw_region - current_yaw_relative)/dt
        
    # lower bound inequality constraints on end-effector orientation
    Ain3 = np.zeros((6, r.n + 6))
    bin3 = np.full(6, np.inf)
    
    Ain3[: r.n, : r.n] = -r.jacobe(r.q)
    
    bin3[3] = -(constraints[0] - current_orientation[0])/dt
    bin3[4] = -(constraints[2] - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        bin3[5] = -(-yaw_region - current_yaw_relative)/dt
    
    # add all the constraints
    Ain = np.vstack([Ain, Ain2, Ain3])
    bin = np.hstack([bin, bin2, bin3])

    # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
    c = np.concatenate(
        (np.zeros(2), -r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)), np.zeros(6))
    )
    
    # c *= 0
    # c = np.zeros(14)

    # Get base to face end-effector - changes rotational movement of the base to correct orientation
    kε = 0.5
    bTe = r.fkine(r.q, include_base=False).A
    θε = math.atan2(bTe[1, -1], bTe[0, -1])
    ε = kε * θε
    c[0] = -ε

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    
    # Solve for the joint velocities qd (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    
    if qd is None:
        print("None")
        qd = np.zeros(8)
        qd[0] = 0.1
    else:
        qd = qd[: r.n] # extract the joint velocities (remove slack variables)
    

    if et > 0.5:
        qd *= 0.5 / et
    
    if et < 0.04:
        return True, qd
    else:
        return False, qd


def step_robot_no_base(r: rtb.ERobot, Tep):
    global constraints

    wTe = r.fkine(r.q)

    eTep = np.linalg.inv(wTe) @ Tep

    # Spatial error
    et = np.sum(np.abs(eTep[:3, -1]))
    # et = np.sum(np.abs(eTeplin[:3, -1]))

    # Gain term (lambda) for control minimisation
    Y = 0.01

    # Quadratic component of objective function
    Q = np.eye(r.n-2 + 6)

    # Joint velocity component of Q
    Q[: r.n-2, : r.n-2] *= Y
    # Q[:2, :2] *= 10.0 / et
    # if (et > 0.2):
    #     Q[:2, :2] *= 1.0 / (et - 0.2) # slow the base the closer we get to the target
    # else:
    #     Q[:2, :2] *= 1.0 / et + 1e4
    # Q[:2, :2] *= (1.0 / et + 1) # slow the base the closer we get to the target
    # Q[:2, :2] *= 1.0 / np.sqrt(et) # slow the base the closer we get to the target
    # Q[:2, :2] *= 1.0 / np.cbrt(et) # slow the base the closer we get to the target
    # print(et)

    # Slack component of Q
    Q[r.n-2 :, r.n-2 :] = (1.0 / et) * np.eye(6)

    v, _ = rtb.p_servo(wTe, Tep, 1.5)

    v[3:] *= 1.3
    # v[:3] *= 3.0
    
    # The equality contraints - ensure the end effector is moving in the correct path
    Aeq = np.c_[r.jacobe(r.q)[:,2:], np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
    beq = v.reshape((6,))

    # The inequality constraints for joint limit avoidance
    Ain = np.zeros((r.n-2 + 6, r.n-2 + 6))
    bin = np.zeros(r.n-2 + 6)

    # The minimum angle (in radians) in which the joint is allowed to approach
    # to its limit
    ps = 0.1

    # The influence angle (in radians) in which the velocity damper
    # becomes active
    pi = 0.9

    # Form the joint limit velocity damper
    Aintmp, bintmp = r.joint_velocity_damper(ps, pi, r.n)
    Ain[:r.n-2,:r.n-2] = Aintmp[:r.n-2, :r.n-2]
    bin[:r.n-2] = bintmp[:r.n-2]
    
    current_orientation = sm.base.tr2rpy(r.fkine(r.q).A)
    current_yaw_relative = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]
    
    
    
    # upper bound inequality constraints on end-effector orientation
    Ain2 = np.zeros((6, r.n + 6-2))
    
    bin2 = np.full(6, np.inf)
    
    Ain2[:, : r.n-2] = r.jacobe(r.q)[:,2:]
    
    yaw_region = constraints[4]
    bin2[3] = (constraints[1] - current_orientation[0])/dt
    bin2[4] = (constraints[3] - current_orientation[1])/dt
    # if (abs(current_yaw_relative) < yaw_region*1.5):
    #     bin2[5] = (yaw_region - current_yaw_relative)/dt
        
    # lower bound inequality constraints on end-effector orientation
    Ain3 = np.zeros((6, r.n-2 + 6))
    bin3 = np.full(6, np.inf)
    
    Ain3[:, : r.n-2] = -r.jacobe(r.q)[:,2:]
    
    bin3[3] = -(constraints[0] - current_orientation[0])/dt
    bin3[4] = -(constraints[2] - current_orientation[1])/dt
    # if (abs(current_yaw_relative) < yaw_region*1.5):
    #     bin3[5] = -(-yaw_region - current_yaw_relative)/dt    
    
    # add all the constraints
    Ain = np.vstack([Ain, Ain2, Ain3])
    bin = np.hstack([bin, bin2, bin3])

    # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
    c = np.concatenate(
        (-r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)), np.zeros(6))
    )
    # c *= np.power(et,2)
    # c = np.zeros(12)
    # Singular here is BAD - problem becomes unsolvable
    
    # c *= 20
    # c[3] = 0

    # Get base to face end-effector - changes rotational movement of the base to correct orientation
    # kε = 0.5
    # bTe = r.fkine(r.q, include_base=False).A
    # θε = math.atan2(bTe[1, -1], bTe[0, -1])
    # ε = kε * θε
    # c[0] = -ε

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[2: r.n+2], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[2: r.n+2], 10 * np.ones(6)]
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    
    
    # x = cp.Variable(len(c))
    # cpconstraints = [
    #     Ain @ x <= bin,
    #     Aeq @ x == beq,
    #     lb <= x,
    #     x <= ub
    # ]
    # prob = cp.Problem(cp.Minimize(0), cpconstraints)  # Pure feasibility problem
    # prob.solve()  # Verbose may show solver's infeasibility report
    # qd = x.value
    # if prob.status == "infeasible":
    #     print("Problem is infeasible due to combined constraints.")
    
    
    if qd is None:
        print("None")
        global move
        move=False
        qd = np.zeros(6)
        qd[0] = 0.1
        
        finite_mask = np.isfinite(bin)
        Ain_finite = Ain[finite_mask]
        bin_finite = bin[finite_mask]
        res = linprog(c=np.zeros(Ain.shape[1]), A_ub=Ain_finite, b_ub=bin_finite)
        if res.status == 2:
            print("Inequality constraints are infeasible!")
            
        if np.linalg.matrix_rank(Aeq) != np.linalg.matrix_rank(np.column_stack((Aeq, beq))):
            print("Equality constraints are infeasible!")
            
        eigenvalues = np.linalg.eigvals(Q)
        if not np.all(eigenvalues >= -1e-10):  # Small tolerance for numerical errors
            print("Q is not positive semi-definite!")
            
        x = cp.Variable(len(c))
        constraints = [
            Ain @ x <= bin,
            Aeq @ x == beq,
            lb <= x,
            x <= ub
        ]
        prob = cp.Problem(cp.Minimize(0), constraints)  # Pure feasibility problem
        prob.solve(verbose=True)  # Verbose may show solver's infeasibility report

        if prob.status == "infeasible":
            print("Problem is infeasible due to combined constraints.")
    else:
        qd = qd[: r.n-2] # extract the joint velocities (remove slack variables)
    
    # qd, f, xu, iterations, lagrangian, iact = quadprog.solve_qp(Q, -c, Ain, bin, Aeq, beq, lb=lb, ub=ub)
    # print(f"Found: {qd}, {f}, {xu}, {iterations}, {lagrangian}, {iact}")

    qd = np.concatenate(([0,0], qd))
    
    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4
    # print("et: ", et)
    if et < 0.04:
        return True, qd
    else:
        return False, qd







def step_robot(r: rtb.ERobot, Tep):
    global constraints

    wTe = r.fkine(r.q)

    eTep = np.linalg.inv(wTe) @ Tep

    # Spatial error
    et = np.sum(np.abs(eTep[:3, -1]))
    # et = np.sum(np.abs(eTeplin[:3, -1]))

    # Gain term (lambda) for control minimisation
    Y = 0.01

    # Quadratic component of objective function
    Q = np.eye(r.n + 6)

    # Joint velocity component of Q - favour mobile base DOF when far, and arm when closer
    Q[: r.n, : r.n] *= Y
    Q[:2, :2] *= 1.0 / et # change 1.0 here to higher values to favour arm over base - explore relation between
    # Q[:2, :2] *= 200.0 / et # change 1.0 here to higher values to favour arm over base - explore relation between
    # if (et > 0.2):
    #     Q[:2, :2] *= 1.0 / (et - 0.2) # slow the base the closer we get to the target
    # else:
    #     Q[:2, :2] *= 1.0 / et + 1e4
    # Q[:2, :2] *= (1.0 / et + 1) # slow the base the closer we get to the target
    # Q[:2, :2] *= 1.0 / np.sqrt(et) # slow the base the closer we get to the target
    # Q[:2, :2] *= 1.0 / np.cbrt(et) # slow the base the closer we get to the target
    # print(et)

    # Slack component of Q
    Q[r.n :, r.n :] = (1.0 / et) * np.eye(6)

    v, _ = rtb.p_servo(wTe, Tep, 1.5)
    
    v[3:] *= 1.3 # emphasise angular error

    # The equality contraints - ensure the end effector is moving in the correct path
    Aeq = np.c_[r.jacobe(r.q), np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
    beq = v.reshape((6,))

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
    
    current_orientation = sm.base.tr2rpy(r.fkine(r.q).A)
    current_yaw_relative = sm.base.tr2rpy(r.fkine(r.q, include_base=False).A)[2]
    
    # upper bound inequality constraints on end-effector orientation
    Ain2 = np.zeros((6, r.n + 6))
    bin2 = np.full(6, np.inf)
    
    Ain2[: r.n, : r.n] = r.jacobe(r.q)
    
    yaw_region = constraints[4]
    bin2[3] = (constraints[1] - current_orientation[0])/dt
    bin2[4] = (constraints[3] - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        bin2[5] = (yaw_region - current_yaw_relative)/dt
        
    # lower bound inequality constraints on end-effector orientation
    Ain3 = np.zeros((6, r.n + 6))
    bin3 = np.full(6, np.inf)
    
    Ain3[: r.n, : r.n] = -r.jacobe(r.q)
    
    bin3[3] = -(constraints[0] - current_orientation[0])/dt
    bin3[4] = -(constraints[2] - current_orientation[1])/dt
    if (abs(current_yaw_relative) < yaw_region*1.5):
        bin3[5] = -(-yaw_region - current_yaw_relative)/dt
    
    # add all the constraints
    Ain = np.vstack([Ain, Ain2, Ain3])
    bin = np.hstack([bin, bin2, bin3])

    # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
    c = np.concatenate(
        (np.zeros(2), -r.jacobm(r.q, start=r.links[17]).reshape((r.n - 2,)), np.zeros(6))
    )
    # c *= np.power(et,2)
    # c = np.zeros(14)
    # Singular here is BAD - problem becomes unsolvable
    
    # c *= 20
    # c[3] = 0

    # Get base to face end-effector - changes rotational movement of the base to correct orientation
    kε = 0.5
    bTe = r.fkine(r.q, include_base=False).A
    θε = math.atan2(bTe[1, -1], bTe[0, -1])
    ε = kε * θε
    c[0] = -ε

    # The lower and upper bounds on the joint velocity and slack variable
    lb = -np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    ub = np.r_[r.qdlim[: r.n], 10 * np.ones(6)]
    
    # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
    qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
    
    if qd is None:
        # print("None")
        qd = np.zeros(8)
        qd[0] = 0.1
    else:
        qd = qd[: r.n] # extract the joint velocities (remove slack variables)
    
    # qd, f, xu, iterations, lagrangian, iact = quadprog.solve_qp(Q, -c, Ain, bin, Aeq, beq, lb=lb, ub=ub)
    # print(f"Found: {qd}, {f}, {xu}, {iterations}, {lagrangian}, {iact}")
    
    
    # wTeBase = r.fkine(r.q, end=r.links[14])

    # eTepBase = np.linalg.inv(wTeBase) @ Tep

    # # Spatial error
    # etBase = np.sum(np.abs(eTepBase[:3, -1]))
    # print("base to target et: ", etBase)

    if et > 0.5:
        qd *= 0.7 / et
    else:
        qd *= 1.4
    # qd[:2] *= 3.0
    # print("et: ", et)
    if et < 0.04:
        return True, qd
    else:
        return False, qd


def inStartPosition(robot):
    current_orientation = sm.base.tr2rpy(robot.fkine(robot.q).A)
    # if (constraints[0] <= current_orientation[0] <= constraints[1]) and (constraints[2] <= current_orientation[1] <= constraints[3]):
    # if np.abs(current_orientation[0] - (constraints[0] + constraints[1])/2) < 1e-2 and np.abs(current_orientation[1] - (constraints[2] + constraints[3])/2) < 1e-2:
    if np.abs(np.sum(robot.qr - robot.q)) < 1e-4:
        return True
    else:
        return False

def moveToStartPosition(robot):
    while not inStartPosition(robot):
        # if ()]
        # print(robot.q)
        # print(robot.qr)
        robot.qd = np.sign(robot.qr - robot.q) * 0.03
        # print(robot.qd)
        env.step(dt)
        # print("\n\n")
        
 
env = swift.Swift()
env.launch(realtime=False, browser=None)
# env.launch(realtime=True, headless=True)
# env.launch()

ax_goal = sg.Axes(0.1)
env.add(ax_goal)

# tmp_ax = sg.Axes(0.1)
# env.add(tmp_ax)

robot = AMIGA()
robot.q = robot.qr
# robot.q = [ 0.     ,     0.    ,      1.37864935 ,-1.03772481 , 1.18356592 ,-0.17217048,   1.38186204 , 0.81170958]
# target 0 0 1
# robot.q = np.array([0, 0, np.pi/2 * 1.4, -3*np.pi/4 * 0.76, np.pi*0.67 * 1.1, np.pi/12 * 1.33, np.pi/2 * 0.65, 0.7 * 1.2])
# env.add(robot, robot_alpha=0.5, collision_alpha=0.5)
env.add(robot)

print(robot)

arrived = False
dt = 0.025

# Behind
env.set_camera_pose([-2, 3, 0.7], [-2, 0.0, 0.5])
wTep = robot.fkine(robot.qr) * sm.SE3.Rz(np.pi)
wTep.A[:3, :3] = np.diag([-1, 1, -1])
wTep.A[0, -1] -= 4.0
wTep.A[1, -1] -= 2.0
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


def get_user_input():
    global ax_goal
    global move
    global quit
    while True:
        user_command = input("Command: ").split()
        if len(user_command) == 3:
            command_values = [float(c) for c in user_command]
            tmp = ax_goal.T
            tmp[0:3, 3] = command_values
            ax_goal.T = tmp
            print(f"New T: {ax_goal.T}")
        elif len(user_command) == 1:
            global move
            if (user_command[0] == "go"):
                move = True
            elif (user_command[0] == "stop"):
                move = False

# tmp = sm.base.rpy2tr(0,0,0)
# tmp[:3,-1] = [1,1,1]
# rect = sg.Cuboid((1,1,1), base=sm.SE3(tmp))
# # rect.T = tmp
# env.add(rect)

input_thread = threading.Thread(target=get_user_input)
input_thread.daemon = True  # Make the thread exit when the main program exits.
input_thread.start()

old_target = ax_goal.T
# counter = False
# counter = 0

target_list = [[0.39497822, 0.24613069, 0.99438074],
               [-0.84729065, -0.66310873, 0.50653905],
               [0.93892338, 0.13082024, 0.85464844],
               [-0.30708924,  0.37792361,  1.12673749],
               [-0.50273776, 0.15841949, 0.81785115]]
# env.hold()

if not inStartPosition(robot):
    print("moving to start position")
    moveToStartPosition(robot)
else:
    print("already in start position")
    


# robot._T = np.array([[ 0.3823394 ,  0.92402196 , 0.      ,   -1.43792316],
# [-0.92402196 , 0.3823394  , 0.     ,    -1.9532973 ],
# [ 0.      ,    0.      ,    1.   ,       0.        ],
# [ 0.      ,    0.     ,     0.  ,        1.        ]])
# robot.q[:2] = 0

counter = 0
start_time = time.time()
while not False:
    # print(robot.grippers[0].tool)

    # rect.scale = [5,5,5]
    # tmp = sm.base.rpy2tr(0,0,np.pi/4)
    # tmp[:3,-1] = [1,3,1]
    # # rect = sg.Cuboid((2,1,1), base=sm.SE3(tmp))
    # rect.T = tmp
    # rect.scale *= 2
    # rect.scale /= 2
    # if (counter > 50):
    #    # update the base positions to move the robot according to odometry readings
    #     # tmp = robot.q
    #     # tmp[:2] = [1, np.pi/2]
    #     # robot.q = tmp
        
    #     # robot._T = sm.SE3(0, 0, 0).A
        
    #     tmp = sm.base.rpy2tr(0, 0, np.pi/2)
    #     tmp[:3,-1] = [0,0,0]
    #     robot._T = tmp
        
    #     # tmp = robot._T
    #     # tmp[:3,-1] = [0,0,0]
    #     # robot._T = tmp
    #     counter = 0
    
    if (move):
        # wTeBase = robot.fkine(robot.q, end=robot.links[14])
        # eTepBase = np.linalg.inv(wTeBase) @ ax_goal.T
        # etBase = np.sum(np.abs(eTepBase[:3, -1]))
    
        # if (etBase > 1.8):
        arrived, qd = step_robot_physical(robot,ax_goal.T,dt)
        counter = counter+1
        # qd = np.zeros(8)
        # qd[6] = 0.1
        # qd[:2] = 2*qd[:2]*np.power(np.e,-50*np.power(qd[:2],2)) + qd[:2]
        # else:
        # arrived, qd = step_robot_no_base(robot,ax_goal.T)
        # print(qd)
        # qd = np.zeros(8)
        # qd[0] = 0.1
    else:
        qd = np.zeros(8)
    
    # print(robot.qd)
    
    if (arrived):
        # print(".", end="")
        qd = np.zeros(8)
    
    # robot.qd[:2] = (robot.qd[:2] + qd[:2])/2
    # robot.qd[2:] = qd[2:]
    # print("qd: ", qd)
    robot.qd = qd
    
    env.step(dt)
    # print("t: ", env.sim_time, "qd: ", robot.qd, "\n")
    # print(robot.q)
    
    # print(robot.)
    # Reset bases
    base_new = robot.fkine(robot._q, start=robot.links[14], end=robot.links[15])
    robot._T = base_new.A
    robot.q[:2] = 0
    # env.step(dt)
    
    # tmp = (robot.fkine(robot.q, end=robot.links[25]).A * sm.SE3(0,0,0.14)) @ sm.base.rpy2tr(0,np.pi/10,-np.pi/2)
    # tmp_ax.T = tmp
    # # print(tmp)
    # tmp = tmp_ax.T
    # tmp = tmp @ sm.base.rpy2tr(np.pi/2,0,0)
    # tmp[:3,-1] += 0.
    # tmp = robot.fkine(robot.q, end=robot.grippers[0].links[4])
    # if (not move):
    #     tmp = robot.fkine(robot.q)
    # else:
    #     tmp = robot.fkine(robot.q) @ sm.SE3(0.1, 0, 0)

    # tmp_ax.T = tmp
    # print(robot.grippers[0].links[4], "\n\n\n")
    # print(dir(robot.grippers[0].links[4]), "\n\n\n")
    # print(robot.grippers[0].links[4]._T, "\n\n\n")
    # print(robot.fkine(robot.q, end=robot.grippers[0].links[4]), "\n\n\n\n")
    
    
    
    # counter += 1
    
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
    
    
    tpos = ax_goal.T[0:3,-1]    
    pos = robot.fkine(robot._q, end=robot.links[23]).A[0:3,-1]    
    base_pos = robot.fkine(robot._q, end=robot.links[14]).A[0:3,-1]
    
    # only update this after a change in position of the target
    if any(tpos != old_target[0:3,-1]):
        d = tpos - pos
        d1 = tpos - base_pos
        new_roll = sm.base.tr2rpy(ax_goal.T)[0]
        new_pitch = np.clip(np.arctan2(-d[2], np.sqrt(d[0]**2 + d[1]**2)), constraints[2], constraints[3])
        new_yaw = np.arctan2(d1[1], d1[0])

        new_T = sm.base.rpy2tr(new_roll, new_pitch, new_yaw)
        new_T[0:3,-1] = tpos
        ax_goal.T = new_T
    else:
        d1 = tpos - base_pos
        new_yaw = np.arctan2(d1[1], d1[0])
        
        # d = tpos - pos
        # new_pitch = np.clip(np.arctan2(-d[2]/2, np.sqrt(d[0]**2 + d[1]**2)), constraints[2], constraints[3])
        
        torientation = sm.base.tr2rpy(ax_goal.T)
        # new_T = sm.base.rpy2tr(torientation[0], new_pitch, new_yaw)
        new_T = sm.base.rpy2tr(torientation[0], torientation[1], new_yaw)
            
        new_T[0:3,-1] = tpos
        ax_goal.T = new_T
        
    old_target = ax_goal.T
        

    
    # if (arrived):
    #     tmp = ax_goal.T
    #     tmp[0:2, 3] *= -1
    #     ax_goal.T = tmp
        
    # print(ax_goal.T, "\n")
    
    # if (arrived):
    #     tmp = ax_goal.T
    #     # tmp[0:3, 3] = np.concatenate((np.random.uniform(-1.5, 1.5, size=2),
    #     #                               np.random.uniform(0.1, 1.5, size=1)))
    #     tmp[0:3, 3] = np.concatenate((np.random.uniform(-1.5, 1.5, size=2),
    #                                   [1.0]))
    #     # tmp[:3, 3] = [2.02557213, -1.1379895, 0.27930938]
    #     # tmp[2,3] = 1.6
    #     # tmp[:3,-1] = target_list[counter]
    #     # counter = counter + 1
    #     ax_goal.T = tmp
        
    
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
    
    
            
    # counter = counter + 1
    if (counter == 2000):
        current_time = time.time()
        time_elapsed = current_time - start_time
        print(f"time elapsed: {time_elapsed}")
        print(f"frequency: {2000/time_elapsed}")

env.hold()
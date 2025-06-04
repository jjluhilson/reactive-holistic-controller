import swift
import roboticstoolbox as rtb
import spatialgeometry as sg
import spatialmath as sm
import qpsolvers as qp
import numpy as np
import math
from pathlib import Path

from amiga import AMIGA

class Controller():
    def __init__(self, robot: AMIGA, dt=0.025, constraints=[0.6, 0.9, -0.2, 0.2, -0.4, 0.4], realtime=True, headless=False): # load in the robot and create the environment
        
        # create the Swift environment
        self.env = swift.Swift()
        self.env.launch(realtime=realtime, headless=headless)
        
        # create the goal axes
        self.ax_goal = sg.Axes(0.1)
        self.env.add(self.ax_goal)
        
        # get the robot ready
        self.robot = robot
        robot.q = robot.qr
        
        # add the robot to the environment
        # self.env.add(robot, collision_alpha=1, robot_alpha=0.2)
        self.env.add(robot)
        
        self.dt = dt
        self.constraints = constraints
        self.arrived = False
        self.failed = False
        self.arrived_threshold_xy = 0.05
        self.arrived_threshold_z = 0.008
        
        # create the collision detection objects
        file_path = Path().absolute() # for this to work, the script MUST be run from within the reactive-holistic-controller subdirectory
        
        # upper arm
        self.upper_arm = sg.Mesh(
            filename= str(file_path / "amiga_description/universal_robot/ur_description/meshes/ur10e/collision/upperarm.stl"),
            color=[34, 143, 201],
            pose = robot.fkine(robot._q, end=robot.links[19]).A * sm.SE3.Rx(np.pi/2) * sm.SE3.Ry(-np.pi/2) * sm.SE3.Ty(0.1762)
        )
        # camera
        self.zed2 = sg.Cuboid(
            scale=[0.18, 0.05, 0.21],
            color=[34, 143, 201],
            pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0,0,0.05625) * sm.SE3.Ry(0.025)
        )
        # gripper
        self.gripper = sg.Cuboid(
            scale=[0.24, 0.25, 0.15], 
            color=[255, 143, 78],
            pose = robot.fkine(robot._q, end=robot.links[25]).A * sm.SE3(0, -0.12, 0.0105)
        )
        # base
        self.main_base = sg.Cuboid(
            scale=[0.66, 0.285, 0.5], 
            color=[100, 255, 78],
            pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(0,0,0.08)
        )
        # lower base
        self.lower_base = sg.Cuboid(
            scale=[0.95, 0.55, 0.4], 
            color=[100, 176, 139],
            pose = robot.fkine(robot._q, end=robot.links[1]).A * sm.SE3(-0.03,0,0.02)
        )
        
        # to check if arrived after a timeout
        self.target_hitbox = sg.Cuboid(
            # scale=[0.05, 0.06, 0.064],
            scale=[0.15, 0.15, 0.064],
            color=[255, 255, 255],
            pose = robot.fkine(robot.q) * sm.base.rpy2tr(2.37,0,0)
        )
        # to represent target axis
        self.axis_hitbox = sg.Cuboid(
            scale=[0, 0, 0],
            color=[255, 255, 255],
            pose = self.ax_goal.T
        )
        
    def step_env(self):
        # Reset the base to its actual position - the virtual joints modelling its motion do not actually move the base so this is required
        base_new = self.robot.fkine(self.robot._q, start=self.robot.links[14], end=self.robot.links[15])
        self.robot._T = base_new.A
        self.robot.q[:2] = 0
        
        self.env.step(self.dt)
        
        if (self.check_collisions()):
            self.env.add(self.upper_arm)
            self.env.add(self.zed2)
            self.env.add(self.gripper)
            self.env.add(self.main_base)
            self.env.add(self.lower_base)
            return False
        return True
    
    def hold_env(self):
        self.env.hold()
        
    def get_spatial_error(self):
        # Calculate spatial error
        wTe = self.robot.fkine(self.robot.q)

        # eTeplin = self.ax_goal.T - wTe.A
        # et_new = np.sum(np.abs(eTeplin[:3, -1]))

        eTep = np.linalg.inv(wTe) @ self.ax_goal.T
        # et = np.sum(np.abs(eTep[:3, -1]))
        etxy = np.sum(np.abs(eTep[:2, -1]))
        etz = np.abs(eTep[2, -1])

        return etxy, etz
    
    def get_horizontal_base_error(self):
        # Calculate spatial error
        wTe = self.robot.fkine(self.robot.q, end=self.robot.links[14])
        eTep = np.linalg.inv(wTe) @ self.ax_goal.T
        et = np.sum(np.abs(eTep[:2, -1]))
        return et
    
    def generate_grasp_pose(self):
        tpos = self.ax_goal.T[:3,-1]
        pos = self.robot.fkine(self.robot._q, end=self.robot.links[23]).A[:3,-1]    
        base_pos = self.robot.fkine(self.robot._q, end=self.robot.links[14]).A[:3,-1]
        
        d_e = tpos - pos
        d_b = tpos - base_pos
        end_effector_orientation = sm.base.tr2rpy(self.ax_goal.T)
    
        new_roll = 0.8
        # new_pitch = np.clip(np.arctan2(-d_e[2], np.sqrt(d_e[0]**2 + d_e[1]**2)), self.constraints[2], self.constraints[3])
        new_pitch = 0.0
        new_yaw = np.arctan2(d_b[1], d_b[0])
        
        new_T = sm.base.rpy2tr(new_roll, new_pitch, new_yaw)
        new_T[:3,-1] = tpos
        self.ax_goal.T = new_T
    
    def step_robot(self):
        self.generate_grasp_pose()
        
        etxy, etz = self.get_spatial_error()

        # Gain term (lambda) for control minimisation
        Y = 0.01

        # Quadratic component of objective function
        Q = np.eye(self.robot.n + 6 + 3)

        # Joint velocity component of Q - favour mobile base DOF when far, and arm when closer
        Q[: self.robot.n, : self.robot.n] *= Y
        # Q[:2, :2] *= 1.0 / et
        Q[0, 0] *= 1.0 / etxy
        Q[1, 1] *= 300.0 / etxy

        # Slack component of Q
        Q[self.robot.n : self.robot.n + 6, self.robot.n : self.robot.n + 6] = (1.0 / etxy) * np.eye(6)
        Q[self.robot.n + 6 :, self.robot.n + 6 :] =  10 * np.eye(3)
        
        # servo_gain = 1.5 + 0.75/(np.power(np.e,(7.5 - 5 * self.get_spatial_error())) + 1)
        v, _ = rtb.p_servo(self.robot.fkine(self.robot.q), self.ax_goal.T, 1.5)

        v[3:] *= 1.3 # emphasise angular error

        # The equality contraints - ensure the end effector is moving in the correct path
        Aeq = np.c_[self.robot.jacobe(self.robot.q), np.eye(6), np.zeros((6,3))] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
        beq = v.reshape((6,))

        # The inequality constraints for joint limit avoidance
        Ain = np.zeros((self.robot.n + 6 + 3, self.robot.n + 6 + 3))
        bin = np.zeros(self.robot.n + 6 + 3)

        # The minimum angle (in radians) in which the joint is allowed to approach
        # to its limit
        ps = 0.1

        # The influence angle (in radians) in which the velocity damper
        # becomes active
        pi = 0.9

        # Form the joint limit velocity damper
        Ain[: self.robot.n, : self.robot.n], bin[: self.robot.n] = self.robot.joint_velocity_damper(ps, pi, self.robot.n)
        
        current_orientation = sm.base.tr2rpy(self.robot.fkine(self.robot.q).A)
        current_yaw_relative = sm.base.tr2rpy(self.robot.fkine(self.robot.q, include_base=False).A)[2]
        
        # upper bound inequality constraints on end-effector orientation
        Ain2 = np.zeros((6, self.robot.n + 6 + 3))
        bin2 = np.full(6, np.inf)
        
        Ain2[:, : self.robot.n] = self.robot.jacobe(self.robot.q)
        Ain2[3:, self.robot.n+6 :] = np.eye(3) # slack for soft constraints
        
        end_yaw = sm.base.tr2rpy(self.robot.fkine(self.robot.q, start=self.robot.links[20]).A)[1]
        yaw_region = self.constraints[5]
        bin2[3] = (self.constraints[1] - current_orientation[0])/self.dt
        bin2[4] = (self.constraints[3] - current_orientation[1])/self.dt
        bin2[5] = (self.constraints[5] - end_yaw)/self.dt
        # if (abs(current_yaw_relative) < yaw_region*1.5):
        #     bin2[5] = (yaw_region - current_yaw_relative)/self.dt
            
        # lower bound inequality constraints on end-effector orientation
        Ain3 = np.zeros((6, self.robot.n + 6 + 3))
        bin3 = np.full(6, np.inf)
        
        Ain3[:, : self.robot.n] = -self.robot.jacobe(self.robot.q)
        Ain3[3:, self.robot.n+6 :] = np.eye(3) # slack for soft constraints
        
        bin3[3] = -(self.constraints[0] - current_orientation[0])/self.dt
        bin3[4] = -(self.constraints[2] - current_orientation[1])/self.dt
        bin2[5] = -(self.constraints[4] - end_yaw)/self.dt
        # if (abs(current_yaw_relative) < yaw_region*1.5):
        #     bin3[5] = -(-yaw_region - current_yaw_relative)/self.dt
        
        # add all the constraints
        Ain = np.vstack([Ain, Ain2, Ain3])
        bin = np.hstack([bin, bin2, bin3])

        # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
        c = np.concatenate(
            (np.zeros(2), -self.robot.jacobm(self.robot.q, start=self.robot.links[17]).reshape((self.robot.n - 2,)), np.zeros(6), np.zeros(3))
        )

        # Get base to face end-effector - changes rotational movement of the base to correct orientation
        kε = 0.5
        bTe = self.robot.fkine(self.robot.q, include_base=False).A
        θε = math.atan2(bTe[1, -1], bTe[0, -1])
        ε = kε * θε
        c[0] = -ε

        # The lower and upper bounds on the joint velocity and slack variable
        lb = -np.r_[self.robot.qdlim[: self.robot.n], 10 * np.ones(6), 10 * np.ones(3)]
        ub = np.r_[self.robot.qdlim[: self.robot.n], 10 * np.ones(6), 10 * np.ones(3)]
        
        # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
        qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
        
        if qd is None:
            self.failed = True
            print("Controller failed to find a solution")
        else:
            qd = qd[: self.robot.n] # extract the joint velocities (remove slack variables)
        
            if etxy > 0.5:
                qd *= 0.5 / etxy
            
            # qd = qd / 2 # scaling for physical system
            qd[:2] /= 2
            
            if etxy < self.arrived_threshold_xy and etz < self.arrived_threshold_z:
                self.arrived = True
            else:
                self.arrived = False
                
            return qd
        return None

    
    def step_robot_no_base(self):
        self.generate_grasp_pose()
        
        etxy, etz = self.get_spatial_error()

        # Gain term (lambda) for control minimisation
        Y = 0.01

        # Quadratic component of objective function
        Q = np.eye(self.robot.n-2 + 6 + 3)

        # Joint velocity component of Q
        Q[: self.robot.n-2, : self.robot.n-2] *= Y

        # Slack component of Q
        Q[self.robot.n-2 : self.robot.n-2+6, self.robot.n-2 : self.robot.n-2+6] = (1.0 / etxy) * np.eye(6)
        Q[self.robot.n-2 + 6 :, self.robot.n-2 + 6 :] =  10 * np.eye(3)

        v, _ = rtb.p_servo(self.robot.fkine(self.robot.q), self.ax_goal.T, 1.5)

        v[3:] *= 1.3
        # v[:3] *= 3.0
        
        # The equality contraints - ensure the end effector is moving in the correct path
        Aeq = np.c_[self.robot.jacobe(self.robot.q)[:,2:], np.eye(6), np.zeros((6,3))] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
        beq = v.reshape((6,))

        # The inequality constraints for joint limit avoidance
        Ain = np.zeros((self.robot.n-2 + 6 + 3, self.robot.n-2 + 6 + 3))
        bin = np.zeros(self.robot.n-2 + 6 + 3)

        # The minimum angle (in radians) in which the joint is allowed to approach
        # to its limit
        ps = 0.1

        # The influence angle (in radians) in which the velocity damper
        # becomes active
        pi = 0.9

        # Form the joint limit velocity damper
        Aintmp, bintmp = self.robot.joint_velocity_damper(ps, pi, self.robot.n)
        Ain[:self.robot.n-2,:self.robot.n-2] = Aintmp[:self.robot.n-2, :self.robot.n-2]
        bin[:self.robot.n-2] = bintmp[:self.robot.n-2]
        
        current_orientation = sm.base.tr2rpy(self.robot.fkine(self.robot.q).A)
        
        
        end_yaw = sm.base.tr2rpy(self.robot.fkine(self.robot.q, start=self.robot.links[20]).A)[1]
        
        # upper bound inequality constraints on end-effector orientation
        Ain2 = np.zeros((6, self.robot.n-2 + 6 + 3))
        
        bin2 = np.full(6, np.inf)
        
        Ain2[:, : self.robot.n-2] = self.robot.jacobe(self.robot.q)[:,2:]
        Ain2[3:, self.robot.n-2+6 :] = np.eye(3) # slack for soft constraints
        
        bin2[3] = (self.constraints[1] - current_orientation[0])/self.dt
        bin2[4] = (self.constraints[3] - current_orientation[1])/self.dt
        bin2[5] = (self.constraints[5] - end_yaw)/self.dt
            
        # lower bound inequality constraints on end-effector orientation
        Ain3 = np.zeros((6, self.robot.n-2 + 6 + 3))
        bin3 = np.full(6, np.inf)
        
        Ain3[:, : self.robot.n-2] = -self.robot.jacobe(self.robot.q)[:,2:]
        Ain3[3:, self.robot.n-2+6 :] = np.eye(3) # slack for soft constraints
        
        bin3[3] = -(self.constraints[0] - current_orientation[0])/self.dt
        bin3[4] = -(self.constraints[2] - current_orientation[1])/self.dt 
        bin2[5] = -(self.constraints[4] - end_yaw)/self.dt
        
        # add all the constraints
        Ain = np.vstack([Ain, Ain2, Ain3])
        bin = np.hstack([bin, bin2, bin3])

        # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
        c = np.concatenate(
            (-self.robot.jacobm(self.robot.q, start=self.robot.links[17]).reshape((self.robot.n - 2,)), np.zeros(6), np.zeros(3))
        )

        # The lower and upper bounds on the joint velocity and slack variable
        lb = -np.r_[self.robot.qdlim[2: self.robot.n], 10 * np.ones(6), 10 * np.ones(3)]
        ub = np.r_[self.robot.qdlim[2: self.robot.n], 10 * np.ones(6), 10 * np.ones(3)]
        
        # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
        qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
        
        if qd is None:
            self.failed = True
            print("Controller failed to find a solution")
        else:
            qd = qd[: self.robot.n-2] # extract the joint velocities (remove slack variables)
            qd = np.concatenate(([0,0], qd))
            
            if etxy > 0.5:
                qd *= 0.5 / etxy
            
            if etxy < self.arrived_threshold_xy and etz < self.arrived_threshold_z:
                self.arrived = True
            else:
                self.arrived = False
                
            return qd
        return None
    
    def step_robot_no_arm(self):
        self.generate_grasp_pose()
        
        etxy, etz = self.get_spatial_error()

        # Gain term (lambda) for control minimisation
        Y = 0.01

        # Quadratic component of objective function
        Q = np.eye(2 + 6) # 2 DOF, 6 slack

        # Joint velocity component of Q - favour mobile base DOF when far, and arm when closer
        Q[: 2, : 2] *= Y
        Q[0, 0] *= 1.0 / etxy
        Q[1, 1] *= 300.0 / etxy

        # Slack component of Q
        # Q[self.robot.n :, self.robot.n :] = (1.0 / et) * np.eye(6)
        # servo_gain = 1.5 + 0.75/(np.power(np.e,(7.5 - 5 * self.get_spatial_error())) + 1)
        v, _ = rtb.p_servo(self.robot.fkine(self.robot.q), self.ax_goal.T, 1.5)

        v[3:] *= 1.3 # emphasise angular error

        # The equality contraints - ensure the end effector is moving in the correct path
        Aeq = np.c_[self.robot.jacobe(self.robot.q)[:,:2], np.eye(6)] # these slack variables allow for some error, the slack variables will compensate to make the problem feasible
        beq = v.reshape((6,))

        # The inequality constraints for joint limit avoidance
        Ain = np.zeros((2 + 6, 2  + 6))
        bin = np.zeros(2  + 6)

        # The minimum angle (in radians) in which the joint is allowed to approach
        # to its limit
        ps = 0.1

        # The influence angle (in radians) in which the velocity damper
        # becomes active
        pi = 0.9

        # Form the joint limit velocity damper
        Ain[: 2, : 2], bin[: 2] = self.robot.joint_velocity_damper(ps, pi, 2)
        
        # current_orientation = sm.base.tr2rpy(self.robot.fkine(self.robot.q).A)
        # current_yaw_relative = sm.base.tr2rpy(self.robot.fkine(self.robot.q, include_base=False).A)[2]
        # end_yaw = sm.base.tr2rpy(self.robot.fkine(self.robot.q, start=self.robot.links[20]).A)
        # print("end yaw: ", end_yaw)
        
        # upper bound inequality constraints on end-effector orientation
        # Ain2 = np.zeros((6, self.robot.n + 6))
        # bin2 = np.full(6, np.inf)
        
        # Ain2[: self.robot.n, : self.robot.n] = self.robot.jacobe(self.robot.q)
        
        # yaw_region = self.constraints[4]
        # if (abs(current_yaw_relative) < yaw_region*1.5):
        #     bin2[5] = (yaw_region - current_yaw_relative)/self.dt
            
        # # lower bound inequality constraints on end-effector orientation
        # Ain3 = np.zeros((6, self.robot.n + 6))
        # bin3 = np.full(6, np.inf)
        
        # Ain3[: self.robot.n, : self.robot.n] = -self.robot.jacobe(self.robot.q)
        
        # if (abs(current_yaw_relative) < yaw_region*1.5):
        #     bin3[5] = -(-yaw_region - current_yaw_relative)/self.dt
        
        # # add all the constraints
        # Ain = np.vstack([Ain, Ain2, Ain3])
        # bin = np.hstack([bin, bin2, bin3])

        # Linear component of objective function: the manipulability Jacobian - cost function uses c^Tx in cost function
        c = np.zeros(2 + 6)

        # Get base to face target - changes rotational movement of the base to correct orientation
        kε = 0.05
    
        # both yaws in world frame
        base_yaw = sm.base.tr2rpy(self.robot.fkine(self.robot.q, end=self.robot.links[14]).A)[2]
        target_yaw = np.arctan2(self.ax_goal.T[1,-1], self.ax_goal.T[0,-1])
        
        θε = base_yaw - target_yaw
        ε = kε * θε
        c[0] = -ε

        # The lower and upper bounds on the joint velocity and slack variable
        lb = -np.r_[self.robot.qdlim[:2], 10 * np.ones(6)]
        ub = np.r_[self.robot.qdlim[:2], 10 * np.ones(6)]
        
        # Solve for the joint velocities dq (this is the first 8 x in the problem. Other 6 are slack variables)
        qd = qp.solve_qp(Q, c, Ain, bin, Aeq, beq, lb=lb, ub=ub, solver="quadprog")
        
        if qd is None:
            self.failed = True
            print("Controller failed to find a solution")
        else:
            qd = qd[: 2] # extract the joint velocities (remove slack variables)
            qd = np.concatenate((qd, np.zeros(6)))
            if etxy > 0.5:
                qd *= 0.5 / etxy
            
            # qd = qd / 2 # scaling for physical system
            qd[:2] /= 2
            
            if etxy < self.arrived_threshold_xy and etz < self.arrived_threshold_z:
                self.arrived = True
            else:
                self.arrived = False
                
            return qd
        return None

    def check_secondary_arrived(self):
        self.target_hitbox.T = self.robot.fkine(self.robot.q, end=self.robot.grippers[0]) * sm.base.rpy2tr(2.37,0,0)
        self.axis_hitbox.T = self.ax_goal.T
        if self.target_hitbox.iscollided(self.axis_hitbox):
            return True
        else:
            return False
    
    def check_collisions(self):
        # upper_arm = self.robot.links[19]
        self.upper_arm.T = self.robot.fkine(self.robot._q, end=self.robot.links[19]).A * sm.SE3.Rx(np.pi/2) * sm.SE3.Ry(-np.pi/2) * sm.SE3.Ty(0.1762)
        self.zed2.T = self.robot.fkine(self.robot._q, end=self.robot.links[25]).A * sm.SE3(0,0,0.05625) * sm.SE3.Ry(0.025)
        self.gripper.T = self.robot.fkine(self.robot._q, end=self.robot.links[25]).A * sm.SE3(0, -0.12, 0.0105)
        self.main_base.T = self.robot.fkine(self.robot._q, end=self.robot.links[1]).A * sm.SE3(0,0,0.08)
        self.lower_base.T = self.robot.fkine(self.robot._q, end=self.robot.links[1]).A * sm.SE3(-0.03,0,0.02)
        
        # perform collision detection
        iscollision = self.robot.links[21].iscollided(self.upper_arm) or self.robot.links[22].iscollided(self.upper_arm) # wrist links with upper arm
        if (iscollision):
            print("wrist with upper arm")
            self.failed = True
            return True
            
        iscollision |= self.robot.links[19].iscollided(self.zed2) or self.upper_arm.iscollided(self.gripper) # gripper / camera with upper arm
        if (iscollision):
            print("gripper/camera with upper arm")
            self.failed = True
            return True
            
        iscollision |= self.robot.links[20].iscollided(self.zed2) or self.robot.links[20].iscollided(self.gripper) # gripper / camera with forearm
        if (iscollision):
            print("gripper / camera with forearm")
            self.failed = True
            return True
            
        iscollision |= self.upper_arm.iscollided(self.main_base) or self.upper_arm.iscollided(self.lower_base) or self.robot.links[20].iscollided(self.main_base) or self.robot.links[20].iscollided(self.lower_base) or self.zed2.iscollided(self.main_base) or self.zed2.iscollided(self.lower_base) or self.gripper.iscollided(self.main_base) or self.gripper.iscollided(self.lower_base) # base with other links
        
        if (iscollision):
            print("base")
            self.failed = True
            return True
        
        return False
    
    def in_start_position(self):
        if np.abs(np.sum(np.abs(self.robot.qr - self.robot.q))) < 1e-2:
            return True
        else:
            return False
    
    def move_to_start_position(self):
        if not self.in_start_position():
            return np.clip(self.robot.qr - self.robot.q, -0.1, 0.1)
        else:
            return np.zeros(8)
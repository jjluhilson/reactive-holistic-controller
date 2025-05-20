#!/usr/bin/env python

import numpy as np
from roboticstoolbox.robot.Robot import Robot
from pathlib import Path
from spatialmath import SE3


class AMIGA(Robot):
    """
    Class that imports a UR10 URDF model

    ``UR3()`` is a class which imports a Universal Robotics UR310 robot
    definition from a URDF file.  The model describes its kinematic and
    graphical characteristics.

    .. runblock:: pycon

        >>> import roboticstoolbox as rtb
        >>> robot = rtb.models.URDF.UR10()
        >>> print(robot)

    Defined joint configurations are:

    - qz, zero joint angle configuration, 'L' shaped configuration
    - qr, vertical 'READY' configuration

    .. codeauthor:: Jesse Haviland
    .. sectionauthor:: Peter Corke
    """

    def __init__(self):
        file_path = Path().absolute()
        print("File path: ", file_path)
        
        links, name, urdf_string, urdf_filepath = self.URDF_read(
            "amiga_description/urdf/amiga.urdf.xacro", file_path
            # f"{cwd}/amiga_description/urdf/amiga.urdf.xacro"
            # "ur_description/urdf/ur10_joint_limited_robot.urdf.xacro"
        )

        super().__init__(
            links,
            name=name.upper(),
            manufacturer="PRL",
            urdf_string=urdf_string,
            urdf_filepath=urdf_filepath,
            gripper_links=links[24]
        )
        
        # Transform tool from gripper
        self.grippers[0].tool = SE3(0.15, -0.03, 0)


        # print("Links: ", links)
        # print("Links shape: ", len(links))
        
        # self.qr = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]) # ready position
        # self.qr = np.array([0, 0, 0, 0, 0, 0]) # ready position
        # self.qr = np.array([0, 0, np.pi, 0, 0, 0, np.pi / 2, 0]) # ready position
        
        
        
        # self.qr = np.array([0, 0, np.pi/2, -3*np.pi/4, np.pi*0.67, 0, 0, 1]) # actual ready position
        # self.qr = np.array([0, 0, np.pi/2, -3*np.pi/4, np.pi*0.67, np.pi/12, np.pi/2, 0.8]) # actual ready position
        self.qr = np.array([0, 0, np.pi/2, -np.pi/2, np.pi*0.67, -np.pi/6, np.pi/2, 0.8]) # actual ready position
        # self.qr = np.array([0, 0, np.pi/2 * 1.4, -3*np.pi/4 * 0.76, np.pi*0.67 * 1.1, np.pi/12 * 1.33, np.pi/2 * 0.65, 0.7 * 1.2]) # actual ready position
        
        self.qz = np.zeros(8)
        # self.qz = np.zeros(16)
        # print(self.qlim)
        # self.qlim[:,5] = [-np.pi/5, np.pi/5]
        # self.links[21].qlim = [-np.pi, -np.pi/4]
        # print(self.qlim)
        
        self.qdlim = np.array(
            # [4.0, 4.0, 2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100, 3.0, 3.0]
            [1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        )

        self.addconfiguration("qr", self.qr)
        self.addconfiguration("qz", self.qz)
        
        # while True:
        #     ...


if __name__ == "__main__":  # pragma nocover

    robot = AMIGA()
    print(robot)
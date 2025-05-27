#!/usr/bin/env python

import numpy as np
from roboticstoolbox.robot.Robot import Robot
from pathlib import Path


class rob(Robot):
    def __init__(self):
        
        links, name, urdf_string, urdf_filepath = self.URDF_read(
            "/urdf/amiga.urdf.xacro"
        )

        super().__init__(
            links,
            name=name.upper(),
            manufacturer="PRL",
            urdf_string=urdf_string,
            urdf_filepath=urdf_filepath,
            gripper_links=links[23]
        )
        
        self.qr = np.array([0, 0, np.pi/2, -3*np.pi/4, np.pi*0.67, 0, 0, 0]) # ready position
        self.qz = np.zeros(8)
        
        self.qdlim = np.array(
            [4.0, 4.0, 2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100, 3.0, 3.0]
        )

        self.addconfiguration("qr", self.qr)
        self.addconfiguration("qz", self.qz)


if __name__ == "__main__":  # pragma nocover

    robot = rob()
    print(robot)
#!/usr/bin/env python

import numpy as np
from roboticstoolbox.robot.Robot import Robot
from pathlib import Path
from spatialmath import SE3


class AMIGA(Robot):
    """
    Class that imports the AMIGA robot
    """

    def __init__(self):
        file_path = Path().absolute()
        print("File path: ", file_path)
        
        links, name, urdf_string, urdf_filepath = self.URDF_read(
            "amiga_description/urdf/amiga.urdf.xacro", file_path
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
        self.grippers[0].tool = SE3(0.18, 0, 0)
        self.qr = np.array([0, 0, np.pi/2, -np.pi/2, np.pi*0.67, -np.pi/6, np.pi/2, 0.8]) # actual ready position
        
        self.qz = np.zeros(8)
        
        self.qdlim = np.array(
            [1.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]
        )

        self.addconfiguration("qr", self.qr)
        self.addconfiguration("qz", self.qz)


if __name__ == "__main__":  # pragma nocover

    robot = AMIGA()
FROM ros:noetic-ros-base
SHELL ["/bin/bash", "-c"]

RUN apt-get update -y && DEBIAN_FRONTEND=noninteractive apt install -y \
    software-properties-common \
    apt-utils \
    wget \
    nano \
    libopenblas-dev \
    git

RUN apt-get update && apt-get install -y \
    python3-catkin-tools \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /root/ros_ws
RUN mkdir src && source /opt/ros/noetic/setup.bash && catkin init

RUN apt-get update -y && \
DEBIAN_FRONTEND=noninteractive rosdep install --rosdistro noetic --ignore-src --from-paths ./src/ -y

RUN pip3 install numpy==1.24 \
                 roboticstoolbox-python==1.1.0 \
                 "qpsolvers<4.4" \
                 pybullet
# Docker build already has matplotlib 3.7 - this is required though
RUN pip3 install qpsolvers[quadprog]

WORKDIR /root/ros_ws
RUN source /opt/ros/noetic/setup.bash && catkin build

RUN pip3 install "py_trees<2.3"
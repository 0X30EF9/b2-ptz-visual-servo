#!/usr/bin/env bash
# Standalone environment setup for ptz_visual_servo (read-only ROS2/CycloneDDS reuse).
# Does NOT modify or restart any existing navigation or inspection services.

source /opt/ros/humble/setup.bash
if [ -f /home/unitree/slam_config/cyclonedds_go2_B2_ws/install/setup.bash ]; then
    source /home/unitree/slam_config/cyclonedds_go2_B2_ws/install/setup.bash
fi
source /home/unitree/jushi/hikmicro_ws/install/setup.bash

export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/unitree/slam_config/cyclonedds_go2_B2_ws/cyclonedds.xml
export ROS_LOCALHOST_ONLY=0
export PYTHONPATH="/home/unitree/jushi/ptz_visual_servo:${PYTHONPATH:-}"

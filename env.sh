#!/usr/bin/env bash
# Generic environment setup for ptz_visual_servo.
# Auto-detects ROS2 distro and optional vendor workspaces if present.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

for distro in jazzy iron humble foxy; do
    if [ -f "/opt/ros/${distro}/setup.bash" ]; then
        source "/opt/ros/${distro}/setup.bash"
        break
    fi
done

# Optional Unitree B2 CycloneDDS & Hikmicro workspaces (loaded only if present)
if [ -f /home/unitree/slam_config/cyclonedds_go2_B2_ws/install/setup.bash ]; then
    source /home/unitree/slam_config/cyclonedds_go2_B2_ws/install/setup.bash
    export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_cyclonedds_cpp}"
    export CYCLONEDDS_URI="${CYCLONEDDS_URI:-file:///home/unitree/slam_config/cyclonedds_go2_B2_ws/cyclonedds.xml}"
    export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-0}"
fi

if [ -f /home/unitree/jushi/hikmicro_ws/install/setup.bash ]; then
    source /home/unitree/jushi/hikmicro_ws/install/setup.bash
fi

export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH:-}"

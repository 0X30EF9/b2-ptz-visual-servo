#!/usr/bin/env bash
set -e

if [ -f "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash" ]; then
  source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
fi

if [ -f /opt/venv/bin/activate ]; then
  source /opt/venv/bin/activate
fi

export PYTHONPATH="/workspaces/b2-ptz-visual-servo:${PYTHONPATH:-}"
exec "$@"

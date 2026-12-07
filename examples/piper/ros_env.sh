#!/usr/bin/env bash
# PIPER_ROS_SETUP may point at a workspace setup file (including rospy/custom msgs).
source "${PIPER_ROS_SETUP:-/opt/ros/noetic/setup.bash}"
export PIPER_ROS_PYTHON="${PIPER_ROS_PYTHON:-/usr/bin/python3}"

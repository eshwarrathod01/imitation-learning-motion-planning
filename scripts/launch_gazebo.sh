#!/bin/bash
# Launch Gazebo simulation environment

# Configuration
WORLD=${1:-"urban_world"}
GUI=${2:-"true"}
VERBOSE=${3:-"false"}

echo "Launching Gazebo simulation..."
echo "World: $WORLD"
echo "GUI: $GUI"
echo ""

# Set Gazebo model path
export GAZEBO_MODEL_PATH=$GAZEBO_MODEL_PATH:$(pwd)/ros_ws/src/il_sim/models

# Set ROS package path
export ROS_PACKAGE_PATH=$ROS_PACKAGE_PATH:$(pwd)/ros_ws/src

# Launch
if [ "$VERBOSE" = "true" ]; then
    roslaunch il_sim ${WORLD}.launch gui:=$GUI verbose:=true
else
    roslaunch il_sim ${WORLD}.launch gui:=$GUI
fi

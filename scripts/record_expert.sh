#!/bin/bash
# Record expert demonstrations using ROS bags

# Configuration
WORLD_NAME=${1:-"urban_world"}
NUM_EPISODES=${2:-50}
OUTPUT_DIR="data/demonstrations"
TOPICS="/camera/image_raw /lidar/points /vehicle/state /ackermann_cmd /collision /traffic_violation"

echo "Recording expert demonstrations..."
echo "World: $WORLD_NAME"
echo "Episodes: $NUM_EPISODES"
echo "Output: $OUTPUT_DIR"

# Create output directory
mkdir -p $OUTPUT_DIR

# Launch Gazebo world
echo "Launching Gazebo world..."
roslaunch il_sim ${WORLD_NAME}.launch &
GAZEBO_PID=$!
sleep 10

# Launch expert controller
echo "Launching expert controller..."
roslaunch il_sim expert_controller.launch &
EXPERT_PID=$!
sleep 5

# Record episodes
for ((i=1; i<=NUM_EPISODES; i++)); do
    echo ""
    echo "Recording episode $i/$NUM_EPISODES..."
    
    # Start recording
    rosbag record -O ${OUTPUT_DIR}/episode_${i}.bag $TOPICS __name:=recorder &
    RECORDER_PID=$!
    
    # Reset environment
    rosservice call /gazebo/reset_world
    sleep 2
    
    # Trigger episode (expert drives until goal or timeout)
    rostopic pub /start_episode std_msgs/Bool "data: true" -1
    
    # Wait for episode completion (monitor /episode_done topic)
    rostopic echo -n 1 /episode_done
    
    # Stop recording
    rosnode kill /recorder
    sleep 2
    
    echo "Episode $i completed"
done

# Shutdown
echo ""
echo "Shutting down..."
kill $EXPERT_PID
kill $GAZEBO_PID

echo "Done! Recorded $NUM_EPISODES episodes to $OUTPUT_DIR"
echo ""
echo "Next step: Preprocess rosbags with:"
echo "python scripts/preprocess_bags.py --input $OUTPUT_DIR --output data/demonstrations"

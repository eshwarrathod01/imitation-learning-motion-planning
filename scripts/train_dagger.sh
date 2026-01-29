#!/bin/bash
# Train DAgger policy

# Configuration
CONFIG=${1:-"configs/dagger.yaml"}
DATA_DIR=${2:-"data/demonstrations"}
DEVICE=${3:-"cuda"}

echo "Training DAgger policy..."
echo "Config: $CONFIG"
echo "Initial data: $DATA_DIR"
echo "Device: $DEVICE"
echo ""

# Ensure Gazebo is running
if ! pgrep -x "gzserver" > /dev/null; then
    echo "Starting Gazebo..."
    roslaunch il_sim urban_world.launch gui:=false &
    GAZEBO_PID=$!
    sleep 10
else
    echo "Gazebo already running"
    GAZEBO_PID=""
fi

# Launch expert controller for labeling
echo "Launching expert controller..."
roslaunch il_sim expert_controller.launch &
EXPERT_PID=$!
sleep 5

# Train with DAgger
python -m src.training.train_dagger \
    --config $CONFIG \
    --data-dir $DATA_DIR \
    --device $DEVICE \
    --seed 42

# Cleanup
echo ""
echo "Shutting down..."
if [ ! -z "$EXPERT_PID" ]; then
    kill $EXPERT_PID
fi
if [ ! -z "$GAZEBO_PID" ]; then
    kill $GAZEBO_PID
fi

echo ""
echo "DAgger training completed!"
echo "Checkpoints saved to checkpoints/dagger/"
echo ""
echo "Aggregated data saved to data/dagger/"

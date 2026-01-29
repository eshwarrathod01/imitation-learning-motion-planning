#!/bin/bash
# Evaluate trained policy

# Configuration
CHECKPOINT=${1:-"checkpoints/bc/best_model.pth"}
CONFIG=${2:-"configs/evaluation.yaml"}
DEVICE=${3:-"cuda"}

echo "Evaluating policy..."
echo "Checkpoint: $CHECKPOINT"
echo "Config: $CONFIG"
echo "Device: $DEVICE"
echo ""

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Checkpoint not found: $CHECKPOINT"
    exit 1
fi

# Launch Gazebo
echo "Launching Gazebo..."
roslaunch il_sim urban_world.launch gui:=true &
GAZEBO_PID=$!
sleep 10

# Run evaluation
python -m src.evaluation.evaluator \
    --checkpoint $CHECKPOINT \
    --config $CONFIG \
    --device $DEVICE

# Shutdown
echo ""
echo "Shutting down Gazebo..."
kill $GAZEBO_PID

echo ""
echo "Evaluation completed!"
echo "Results saved to evaluation_results/"
echo ""
echo "View results:"
echo "- Summary: evaluation_results/evaluation_report.md"
echo "- Metrics: evaluation_results/aggregated_metrics.csv"
echo "- Full data: evaluation_results/evaluation_results.json"

#!/bin/bash
# Train Behavior Cloning policy

# Configuration
CONFIG=${1:-"configs/bc.yaml"}
DATA_DIR=${2:-"data/demonstrations"}
DEVICE=${3:-"cuda"}

echo "Training Behavior Cloning policy..."
echo "Config: $CONFIG"
echo "Data: $DATA_DIR"
echo "Device: $DEVICE"
echo ""

# Activate Python environment (if using virtualenv/conda)
# source venv/bin/activate
# conda activate il_env

# Train
python -m src.training.train_bc \
    --config $CONFIG \
    --data-dir $DATA_DIR \
    --device $DEVICE \
    --seed 42

echo ""
echo "Training completed!"
echo "Checkpoints saved to checkpoints/bc/"
echo ""
echo "Next steps:"
echo "1. Evaluate: bash scripts/evaluate_policy.sh checkpoints/bc/best_model.pth"
echo "2. Run in simulation: roslaunch il_bridge policy_node.launch checkpoint:=checkpoints/bc/best_model.pth"

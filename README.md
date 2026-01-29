# Imitation Learning for Motion Planning

A production-grade end-to-end imitation learning system for autonomous driving motion planning using Behavior Cloning (BC), DAgger, multi-modal sensor fusion, ROS/Gazebo simulation, and safety-critical evaluation.

## 🎯 Overview

This system implements:
- **Algorithms**: Behavior Cloning (BC) and Dataset Aggregation (DAgger)
- **Sensors**: Multi-modal fusion of RGB camera, LiDAR, and vehicle state
- **Simulation**: Full ROS + Gazebo integration with urban scenarios
- **Evaluation**: Safety-critical metrics (collisions, rule violations, comfort)
- **Curriculum Learning**: Progressive training from simple to complex scenarios
- **Expert Controller**: Rule-based controller for generating demonstrations

## 📁 Repository Structure

```
imitation_learning_motion_planning/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── configs/                       # Configuration files
│   ├── bc.yaml                   # Behavior Cloning config
│   ├── dagger.yaml               # DAgger config
│   ├── curriculum.yaml           # Curriculum learning config
│   ├── sensors.yaml              # Sensor configuration
│   └── evaluation.yaml           # Evaluation metrics config
├── data/                         # Data storage
│   ├── demonstrations/           # Expert demonstrations
│   └── dagger/                   # DAgger collected data
├── src/                          # Source code
│   ├── common/                   # Shared utilities
│   │   ├── config.py            # Configuration management
│   │   ├── logger.py            # Logging utilities
│   │   ├── utils.py             # General utilities
│   │   └── seeding.py           # Random seed management
│   ├── datasets/                 # Dataset loaders
│   │   ├── rosbag_dataset.py   # ROS bag dataset
│   │   ├── multimodal_dataset.py # Multi-modal dataset
│   │   └── transforms.py        # Data transforms
│   ├── models/                   # Neural network models
│   │   ├── encoders/            # Sensor encoders
│   │   │   ├── image_encoder.py
│   │   │   ├── lidar_encoder.py
│   │   │   └── state_encoder.py
│   │   ├── policy_net.py        # Policy network
│   │   └── value_net.py         # Value network
│   ├── algorithms/               # Training algorithms
│   │   ├── behavior_cloning.py  # BC implementation
│   │   ├── dagger.py            # DAgger implementation
│   │   └── rollout.py           # Policy rollout manager
│   ├── training/                 # Training scripts
│   │   ├── train_bc.py          # BC training
│   │   ├── train_dagger.py      # DAgger training
│   │   └── curriculum.py        # Curriculum learning
│   ├── evaluation/               # Evaluation framework
│   │   ├── metrics.py           # Metrics computation
│   │   ├── evaluator.py         # Policy evaluator
│   │   ├── rule_checker.py      # Traffic rule checking
│   │   └── comfort.py           # Comfort metrics
│   ├── inference/                # Inference
│   │   ├── policy_runner.py     # Python policy runner
│   │   └── ros_node.py          # ROS policy node
│   └── simulation/               # Simulation components
│       ├── expert_controller.py # Expert controller
│       ├── scenario_manager.py  # Scenario management
│       └── domain_randomization.py # Domain randomization
├── ros_ws/                       # ROS workspace
│   └── src/
│       ├── il_msgs/             # Custom ROS messages
│       ├── il_sim/              # Simulation package
│       └── il_bridge/           # ROS-Python bridge
├── scripts/                      # Shell scripts
│   ├── record_expert.sh         # Record demonstrations
│   ├── train_bc.sh              # Train BC
│   ├── train_dagger.sh          # Train DAgger
│   ├── evaluate_policy.sh       # Evaluate policy
│   └── launch_gazebo.sh         # Launch Gazebo
└── tests/                        # Unit tests
    ├── test_policy_shapes.py    # Model tests
    └── test_metrics.py          # Metrics tests
```

## 🚀 Quick Start

### 1. Installation

#### Prerequisites
- Ubuntu 20.04 / 22.04
- ROS Noetic / ROS 2 Humble
- Python 3.8+
- CUDA 11.8+ (for GPU training)
- Gazebo 11

#### Install Python Dependencies
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

#### Install ROS Dependencies
```bash
# Install ROS (if not already installed)
# Follow: http://wiki.ros.org/noetic/Installation

# Install ROS packages
sudo apt-get install ros-noetic-ackermann-msgs \
                     ros-noetic-gazebo-ros-pkgs \
                     ros-noetic-pointcloud-to-laserscan \
                     ros-noetic-robot-state-publisher

# Build ROS workspace
cd ros_ws
catkin_make
source devel/setup.bash
```

### 2. Data Collection

#### Record Expert Demonstrations
```bash
# Launch Gazebo with urban world
bash scripts/launch_gazebo.sh urban_world true

# In another terminal, record expert demonstrations
bash scripts/record_expert.sh urban_world 50

# Preprocess rosbags
python scripts/preprocess_bags.py \
    --input data/demonstrations \
    --output data/demonstrations
```

### 3. Training

#### Train Behavior Cloning
```bash
bash scripts/train_bc.sh configs/bc.yaml data/demonstrations cuda
```

#### Train DAgger
```bash
bash scripts/train_dagger.sh configs/dagger.yaml data/demonstrations cuda
```

#### Monitor Training
```bash
tensorboard --logdir logs/
```

### 4. Evaluation

```bash
bash scripts/evaluate_policy.sh checkpoints/bc/best_model.pth
```

View results in `evaluation_results/evaluation_report.md`

### 5. Deployment

#### Run Policy in ROS
```bash
# Launch Gazebo
roslaunch il_sim urban_world.launch

# Run policy node
roslaunch il_bridge policy_node.launch \
    checkpoint:=checkpoints/bc/best_model.pth
```

## 📊 Key Features

### Multi-Modal Perception
- **RGB Camera**: ResNet-18/34/50 image encoder
- **LiDAR**: PointNet encoder for 3D point clouds
- **State Vector**: MLP encoder for vehicle dynamics

### Training Algorithms

#### Behavior Cloning (BC)
- Supervised learning from expert demonstrations
- MSE/L1 loss for continuous control
- AdamW optimizer with cosine annealing
- Early stopping and checkpointing

#### DAgger (Dataset Aggregation)
- Iterative policy improvement
- Expert labeling of policy rollouts
- Beta schedule for expert mixing
- Data aggregation strategies: append, replace, mixture

### Curriculum Learning
Four progressive stages:
1. **Stage 1**: Straight roads, no traffic
2. **Stage 2**: Intersections with static obstacles
3. **Stage 3**: Dynamic traffic with scripted vehicles
4. **Stage 4**: Dense urban scenarios with varied conditions

### Safety-Critical Evaluation

#### Collision Metrics
- Collision rate and types (vehicle, pedestrian, static, boundary)
- Time-to-collision estimation

#### Rule Violations
- Red light violations
- Stop sign violations
- Speed limit violations
- Lane departures
- Wrong-way driving
- Crosswalk violations

#### Comfort Metrics
- Longitudinal and lateral jerk
- Maximum and mean accelerations
- Steering smoothness
- Overall comfort score (0-100)

#### Efficiency Metrics
- Success rate
- Time to goal
- Path length
- Mean speed
- Progress ratio

## 🔧 Configuration

### BC Configuration (`configs/bc.yaml`)
```yaml
training:
  batch_size: 64
  num_epochs: 100
  learning_rate: 0.0003
  device: "cuda"

model:
  image_encoder:
    type: "resnet18"
    pretrained: true
    output_dim: 256
  
  policy:
    latent_dim: 640
    action_dim: 2  # [steering, throttle]
```

### Sensor Configuration (`configs/sensors.yaml`)
```yaml
sensors:
  camera:
    topic: "/camera/image_raw"
    width: 640
    height: 480
    
  lidar:
    topic: "/lidar/points"
    type: "velodyne"
    
  state:
    topic: "/vehicle/state"
    components: ["speed", "yaw_rate", "acceleration_x", ...]
```

## 📈 Expected Results

### Behavior Cloning
- **Simple scenarios**: 95%+ success rate, <5% collision rate
- **Complex scenarios**: 80-85% success rate, <15% collision rate
- **Comfort**: Comfort score >70

### DAgger
- **Improvement over BC**: +10-15% success rate
- **Complex scenarios**: 90-98% success rate
- **Robustness**: Better generalization to unseen scenarios

### Curriculum Learning
- **Stage 1**: 98% success, 2% collision
- **Stage 2**: 95% success, 5% collision
- **Stage 3**: 90% success, 10% collision
- **Stage 4**: 85% success, 15% collision

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test
pytest tests/test_policy_shapes.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## 📚 Documentation

### Code Structure
- **Models**: PyTorch neural networks with multi-modal fusion
- **Algorithms**: BC and DAgger with flexible configuration
- **Evaluation**: Comprehensive safety-critical metrics
- **ROS Integration**: Real-time policy execution

### Key Classes
- `PolicyNetwork`: Multi-modal policy network
- `BehaviorCloning`: BC training algorithm
- `DAgger`: DAgger training algorithm
- `PolicyEvaluator`: Evaluation framework
- `ExpertController`: Rule-based expert
- `ScenarioManager`: Curriculum management

## 🔬 Advanced Usage

### Custom Scenarios
Edit `configs/curriculum.yaml` to add custom scenarios:
```yaml
scenarios:
  - type: "custom_intersection"
    traffic_density: 0.5
    static_obstacles: 5
    dynamic_obstacles: 3
```

### Domain Randomization
Configure in `configs/curriculum.yaml`:
```yaml
domain_randomization:
  weather: ["clear", "rain", "fog"]
  lighting: [0.7, 1.3]
  friction: [0.8, 1.2]
```

### Hyperparameter Tuning
Modify training configs for:
- Learning rate schedules
- Batch sizes
- Network architectures
- Loss weights

## 🐛 Troubleshooting

### Common Issues

**Issue**: CUDA out of memory
- **Solution**: Reduce `batch_size` in config

**Issue**: ROS topics not publishing
- **Solution**: Check `roscore` is running, verify topic names with `rostopic list`

**Issue**: Policy outputs NaN
- **Solution**: Check input normalization, reduce learning rate

**Issue**: Low success rate
- **Solution**: Collect more demonstrations, increase training epochs, use curriculum learning

## 📄 License

MIT License - See LICENSE file for details

## 🙏 Acknowledgments

- PyTorch for deep learning framework
- ROS/Gazebo for simulation
- OpenAI Spinning Up for RL resources
- Berkeley DeepDrive for autonomous driving datasets

## 📧 Contact

For questions or issues, please open a GitHub issue or contact [your-email@example.com]

## 🎓 Citation

If you use this code in your research, please cite:
```bibtex
@misc{il_motion_planning2026,
  title={Imitation Learning for Motion Planning},
  author={Your Name},
  year={2026},
  publisher={GitHub},
  url={https://github.com/yourusername/imitation_learning_motion_planning}
}
```

---

**Built with ❤️ for safe autonomous driving**

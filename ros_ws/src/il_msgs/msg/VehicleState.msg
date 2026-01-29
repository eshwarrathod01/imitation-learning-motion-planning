# Vehicle state message for imitation learning
Header header

# Pose
geometry_msgs/Pose pose

# Velocity
float64 velocity_x          # m/s
float64 velocity_y          # m/s
float64 velocity_z          # m/s

# Angular velocity
float64 angular_velocity_x  # rad/s
float64 angular_velocity_y  # rad/s
float64 angular_velocity_z  # rad/s (yaw rate)

# Acceleration
float64 acceleration_x      # m/s^2
float64 acceleration_y      # m/s^2
float64 acceleration_z      # m/s^2

# Control inputs
float64 steering_angle      # rad
float64 throttle            # [0, 1]
float64 brake               # [0, 1]

# Status
bool is_safe                # Safety status
uint8 mode                  # 0: manual, 1: autonomous, 2: expert

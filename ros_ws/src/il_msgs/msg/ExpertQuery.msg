# Expert query request/response for DAgger
Header header

# Request fields
bool query_expert           # True to request expert action
sensor_msgs/Image image     # Current camera image
sensor_msgs/PointCloud2 lidar  # Current LiDAR scan
VehicleState vehicle_state  # Current vehicle state

# Response fields
float64 expert_steering     # Expert steering angle
float64 expert_throttle     # Expert throttle
float64 expert_confidence   # Expert confidence

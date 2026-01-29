# Collision event message
Header header

# Collision type
uint8 VEHICLE = 0
uint8 PEDESTRIAN = 1
uint8 STATIC_OBJECT = 2
uint8 BOUNDARY = 3

uint8 collision_type

# Collision details
geometry_msgs/Point contact_point
geometry_msgs/Vector3 contact_force
float64 impact_velocity  # m/s

# Object information
string object_name
string object_id

# Severity
float64 severity_score  # [0, 1], higher = more severe

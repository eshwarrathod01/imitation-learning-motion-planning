# Traffic rule violation message
Header header

# Violation types
uint8 RED_LIGHT = 0
uint8 STOP_SIGN = 1
uint8 SPEED_LIMIT = 2
uint8 LANE_DEPARTURE = 3
uint8 WRONG_WAY = 4
uint8 CROSSWALK = 5
uint8 UNSAFE_LANE_CHANGE = 6

uint8 violation_type

# Violation details
geometry_msgs/Pose vehicle_pose
float64 speed                # m/s
float64 speed_limit          # m/s (for speed violations)
float64 distance_to_line     # m (for lane departures)

# Context
string location_description
float64 severity_score       # [0, 1]
bool is_critical             # Critical violation flag

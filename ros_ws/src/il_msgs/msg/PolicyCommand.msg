# Policy command output
Header header

# Action
float64 steering_angle  # rad, [-max_steer, max_steer]
float64 throttle        # [0, 1]
float64 brake           # [0, 1]

# Auxiliary outputs
float64 confidence      # [0, 1], policy confidence
float64[] latent_state  # Latent representation (optional)

# Metadata
string policy_name
int64 iteration
bool is_expert          # True if from expert controller

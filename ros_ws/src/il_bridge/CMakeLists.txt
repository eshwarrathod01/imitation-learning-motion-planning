cmake_minimum_required(VERSION 3.0.2)
project(il_bridge)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  sensor_msgs
  nav_msgs
  ackermann_msgs
  cv_bridge
  tf
  tf2_ros
  il_msgs
  message_filters
)

catkin_package(
  CATKIN_DEPENDS
    rospy
    std_msgs
    geometry_msgs
    sensor_msgs
    nav_msgs
    ackermann_msgs
    cv_bridge
    tf
    tf2_ros
    il_msgs
    message_filters
)

catkin_python_setup()

# Install Python nodes
catkin_install_python(PROGRAMS
  scripts/policy_node.py
  scripts/data_recorder_node.py
  scripts/vehicle_state_publisher.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# Install launch files
install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)

# Install config files
install(DIRECTORY config/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/config
)

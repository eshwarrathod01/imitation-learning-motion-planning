"""
ROS node for policy inference in real-time.
"""

import rospy
import torch
import numpy as np
from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import Twist
from ackermann_msgs.msg import AckermannDriveStamped
import cv2
from cv_bridge import CvBridge
import sensor_msgs.point_cloud2 as pc2

from ..models.policy_net import PolicyNetwork
from ..common.config import load_config
from ..common.utils import load_checkpoint


class PolicyNode:
    """ROS node for running trained policy."""
    
    def __init__(self):
        """Initialize policy node."""
        rospy.init_node('il_policy_node', anonymous=True)
        
        # Load configuration
        config_path = rospy.get_param('~config', 'configs/bc.yaml')
        self.config = load_config(config_path)
        
        # Setup device
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() and rospy.get_param('~use_cuda', True)
            else 'cpu'
        )
        
        # Load policy
        checkpoint_path = rospy.get_param('~checkpoint', 'checkpoints/bc/best_model.pth')
        self.policy = self._load_policy(checkpoint_path)
        self.policy.eval()
        
        # CV Bridge for image conversion
        self.bridge = CvBridge()
        
        # Observation buffers
        self.latest_image = None
        self.latest_lidar = None
        self.latest_state = None
        self.hidden = None
        
        # Control parameters
        self.control_rate = rospy.get_param('~control_rate', 20)  # Hz
        self.max_steering = rospy.get_param('~max_steering', 0.5)  # radians
        self.max_speed = rospy.get_param('~max_speed', 15.0)  # m/s
        
        # Subscribers
        self.image_sub = rospy.Subscriber(
            '/camera/image_raw',
            Image,
            self.image_callback,
            queue_size=1
        )
        
        self.lidar_sub = rospy.Subscriber(
            '/lidar/points',
            PointCloud2,
            self.lidar_callback,
            queue_size=1
        )
        
        self.state_sub = rospy.Subscriber(
            '/vehicle/state',
            Float32MultiArray,
            self.state_callback,
            queue_size=1
        )
        
        # Publisher
        self.control_pub = rospy.Publisher(
            '/ackermann_cmd',
            AckermannDriveStamped,
            queue_size=1
        )
        
        # Control timer
        self.control_timer = rospy.Timer(
            rospy.Duration(1.0 / self.control_rate),
            self.control_callback
        )
        
        rospy.loginfo("Policy node initialized")
    
    def _load_policy(self, checkpoint_path: str) -> PolicyNetwork:
        """Load policy from checkpoint."""
        from ..models.policy_net import build_policy_network
        
        policy = build_policy_network(self.config.to_dict())
        
        checkpoint = load_checkpoint(
            checkpoint_path,
            policy,
            device=self.device
        )
        
        rospy.loginfo(f"Loaded policy from {checkpoint_path}")
        rospy.loginfo(f"Epoch: {checkpoint.get('epoch', 'unknown')}")
        
        return policy
    
    def image_callback(self, msg: Image) -> None:
        """Process image message."""
        try:
            # Convert ROS Image to OpenCV format
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            self.latest_image = cv_image
        except Exception as e:
            rospy.logerr(f"Image callback error: {e}")
    
    def lidar_callback(self, msg: PointCloud2) -> None:
        """Process LiDAR point cloud message."""
        try:
            # Convert PointCloud2 to numpy array
            points = list(pc2.read_points(msg, skip_nans=True))
            points_array = np.array(points, dtype=np.float32)
            self.latest_lidar = points_array
        except Exception as e:
            rospy.logerr(f"LiDAR callback error: {e}")
    
    def state_callback(self, msg: Float32MultiArray) -> None:
        """Process vehicle state message."""
        try:
            self.latest_state = np.array(msg.data, dtype=np.float32)
        except Exception as e:
            rospy.logerr(f"State callback error: {e}")
    
    def control_callback(self, event) -> None:
        """Compute and publish control commands."""
        # Check if we have all required observations
        if self.latest_image is None:
            rospy.logwarn_throttle(1.0, "Waiting for image data...")
            return
        
        if self.latest_state is None:
            rospy.logwarn_throttle(1.0, "Waiting for state data...")
            return
        
        try:
            # Prepare observations
            observations = self._prepare_observations()
            
            # Run policy
            with torch.no_grad():
                actions, self.hidden = self.policy(observations, self.hidden)
                actions = actions.cpu().numpy()[0]
            
            # Denormalize actions
            steering = actions[0] * self.max_steering
            throttle = actions[1]
            
            # Convert throttle to speed command
            speed = (throttle + 1.0) / 2.0 * self.max_speed  # Map [-1,1] to [0, max_speed]
            
            # Publish control command
            self._publish_control(steering, speed)
            
        except Exception as e:
            rospy.logerr(f"Control callback error: {e}")
    
    def _prepare_observations(self) -> dict:
        """Prepare observations for policy."""
        observations = {}
        
        # Process image
        if self.latest_image is not None:
            # Apply transforms (resize, normalize)
            from ..datasets.transforms import ImageTransform
            image_transform = ImageTransform(
                resize=(224, 224),
                augment=False
            )
            from PIL import Image as PILImage
            pil_image = PILImage.fromarray(self.latest_image)
            image_tensor = image_transform(pil_image)
            observations['image'] = image_tensor.unsqueeze(0).to(self.device)
        
        # Process LiDAR
        if self.latest_lidar is not None:
            from ..datasets.transforms import LiDARTransform
            lidar_transform = LiDARTransform(
                max_points=50000,
                normalize=True,
                augment=False
            )
            lidar_tensor = lidar_transform(self.latest_lidar)
            observations['lidar'] = lidar_tensor.unsqueeze(0).to(self.device)
        
        # Process state
        if self.latest_state is not None:
            state_tensor = torch.from_numpy(self.latest_state).float()
            observations['state'] = state_tensor.unsqueeze(0).to(self.device)
        
        return observations
    
    def _publish_control(self, steering: float, speed: float) -> None:
        """Publish control command."""
        msg = AckermannDriveStamped()
        msg.header.stamp = rospy.Time.now()
        msg.drive.steering_angle = float(steering)
        msg.drive.speed = float(speed)
        
        self.control_pub.publish(msg)
    
    def run(self) -> None:
        """Run the node."""
        rospy.loginfo("Policy node running...")
        rospy.spin()


if __name__ == '__main__':
    try:
        node = PolicyNode()
        node.run()
    except rospy.ROSInterruptException:
        pass

"""On the PC: map -> odom from slam_toolbox (tf) as one small PoseStamped on /slam/map_odom, 5 times a second, so
the robot's server gets the drift correction without having to receive all of /tf over Wi-Fi."""
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from tf2_ros import Buffer, TransformListener

rclpy.init()
n = Node('slam_relay')
buf = Buffer()
TransformListener(buf, n)
pub = n.create_publisher(PoseStamped, '/slam/map_odom', 1)


def tick():
    try:
        t = buf.lookup_transform('map', 'odom', rclpy.time.Time())
    except Exception:
        return  # no map yet
    m = PoseStamped()
    m.header = t.header
    m.pose.position.x, m.pose.position.y = t.transform.translation.x, t.transform.translation.y
    m.pose.orientation = t.transform.rotation
    pub.publish(m)


n.create_timer(0.2, tick)
rclpy.spin(n)

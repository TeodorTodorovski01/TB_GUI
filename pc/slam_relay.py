"""On the PC: map -> odom from slam_toolbox (tf) as one small PoseStamped on /slam/map_odom, 5 times a second, so
the robot's server gets the drift correction without having to receive all of /tf over Wi-Fi.
ODOM_TF=1 (real robot): the Create 3 is only on the robot's USB link, so its odom -> base_link TF never reaches the PC:
make it here from the server's copy of /odom (/tbgui/odom), with the robot's own stamps."""
import os
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import Buffer, TransformBroadcaster, TransformListener

rclpy.init()
n = Node('slam_relay')
buf = Buffer()
TransformListener(buf, n)
pub = n.create_publisher(PoseStamped, '/slam/map_odom', 1)
if os.environ.get('ODOM_TF') == '1':
    tfb = TransformBroadcaster(n)

    def on_odom(m):
        t = TransformStamped()
        t.header, t.child_frame_id = m.header, m.child_frame_id
        p = m.pose.pose.position
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = p.x, p.y, p.z
        t.transform.rotation = m.pose.pose.orientation
        tfb.sendTransform(t)
    n.create_subscription(Odometry, '/tbgui/odom', on_odom, qos_profile_sensor_data)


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

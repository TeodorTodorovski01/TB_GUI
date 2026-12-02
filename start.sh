#!/bin/bash
source /opt/ros/jazzy/setup.bash
[ -f /etc/turtlebot4/setup.bash ] && source /etc/turtlebot4/setup.bash
# Fast DDS shared-memory transport delivers no data on this Pi (topics seen, 0 msgs); UDP works
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
ros2 run web_video_server web_video_server --ros-args -p port:=8081 &
# server.py restarts if it dies: a crash inside OpenCV / ROS C code kills the whole process (seen once: malloc abort).
# -X faulthandler prints every thread's Python stack on such a crash, to find the cause in journalctl -u tb4web
ulimit -c 0  # no core file: writing one takes ~25 s on the Pi; the faulthandler stack is enough
while true; do
  python3 -X faulthandler /home/ubuntu/webui/server.py
  echo "server.py exited with $?, restarting in 2 s"
  sleep 2
done &
wait

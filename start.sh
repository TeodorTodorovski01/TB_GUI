#!/bin/bash
source /opt/ros/jazzy/setup.bash
[ -f /etc/turtlebot4/setup.bash ] && source /etc/turtlebot4/setup.bash
# Fast DDS shared-memory transport delivers no data on this Pi (topics seen, 0 msgs); UDP works
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4
ros2 run web_video_server web_video_server --ros-args -p port:=8081 &
python3 /home/ubuntu/webui/server.py &
wait

#!/bin/bash
# SLAM for the robot on this PC (same Wi-Fi as the robot): slam_toolbox + the relay that sends the drift correction to
# the robot's server.     pc/slam.sh        start (builds the image the first time, a few minutes)
#                         pc/slam.sh stop   stop        pc/slam.sh log   follow its log
cd "$(dirname "$0")" || exit 1
case "$1" in
  stop) podman rm -f tbslam >/dev/null 2>&1; echo stopped; exit ;;
  log) exec podman logs -f tbslam ;;
esac
podman image exists tbgui-pc || podman build -t tbgui-pc -f Containerfile . || exit 1
podman rm -f tbslam >/dev/null 2>&1
# robot: ROS domain 0, Fast DDS, plain discovery; UDPv4 as on the robot
podman run -d --name tbslam --network host --ipc host -e ROS_DOMAIN_ID=0 -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
  -v "$PWD":/pc:ro,z tbgui-pc bash -c "source /opt/ros/jazzy/setup.bash &&
    (python3 /pc/slam_relay.py &) &&
    exec ros2 launch slam_toolbox online_async_launch.py slam_params_file:=/pc/slam_params.yaml autostart:=true"  # lifecycle node: the launch configures + activates it >/dev/null &&
  echo "SLAM running (pc/slam.sh log to watch, pc/slam.sh stop to end)"

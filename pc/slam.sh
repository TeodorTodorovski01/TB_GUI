#!/bin/bash
# SLAM for the robot on this PC (same Wi-Fi as the robot): slam_toolbox + the relay that sends the drift correction to
# the robot's server.     pc/slam.sh        start (builds the image the first time, a few minutes)
#                         pc/slam.sh stop   stop        pc/slam.sh log   follow its log
# pc/slam.sh sim [stop|log]: the same for the PC simulator (.ci/demo.sh, ROS domain 42) in its own container
# (tbslam-sim), so the real robot's (tbslam, domain 0) and the simulator's never mix.
cd "$(dirname "$0")" || exit 1
NAME=tbslam DOMAIN=0
[ "$1" = sim ] && { NAME=tbslam-sim DOMAIN=42; shift; }
case "$1" in
  stop) podman rm -f $NAME >/dev/null 2>&1; echo stopped; exit ;;
  log) exec podman logs -f $NAME ;;
esac
podman image exists tbgui-pc || podman build -t tbgui-pc -f Containerfile . || exit 1
podman rm -f $NAME >/dev/null 2>&1
# Fast DDS, plain discovery; UDPv4 as on the robot
podman run -d --name $NAME --network host --ipc host -e ROS_DOMAIN_ID=$DOMAIN -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 \
  -v "$PWD":/pc:ro,z tbgui-pc bash -c "source /opt/ros/jazzy/setup.bash &&
    (python3 /pc/slam_relay.py &) &&
    exec ros2 launch slam_toolbox online_async_launch.py slam_params_file:=/pc/slam_params.yaml autostart:=true" >/dev/null &&
  echo "SLAM running as $NAME on ROS domain $DOMAIN (log: pc/slam.sh $([ $DOMAIN = 42 ] && echo "sim ")log)"

#!/bin/bash
# SLAM + Nav2 for the robot on this PC (same Wi-Fi as the robot): slam_toolbox, the relay that sends the drift correction
# to the robot's server, and Nav2 (navigation_launch: SLAM gives map -> odom, so no AMCL / map server).     pc/slam.sh        start (builds the image the first time, a few minutes)
#                         pc/slam.sh stop   stop        pc/slam.sh log   follow its log
# pc/slam.sh sim [stop|log]: the same for the PC simulator (.ci/demo.sh, ROS domain 42) in its own container
# (tbslam-sim), so the real robot's (tbslam, domain 0) and the simulator's never mix.
cd "$(dirname "$0")" || exit 1
NAME=tbslam DOMAIN=0 BAGS=~/tb_bags  # bags: pc/record.py records each search / return / follow
SIM= NET="-e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e ROS_STATIC_PEERS=${TB_ROBOT:-192.168.110.160}"
[ "$1" = sim ] && { NAME=tbslam-sim DOMAIN=42 BAGS=~/tb_bags/sim SIM=sim NET=; shift; }
close() { podman exec $NAME pkill -INT -f 'ros2 bag record' >/dev/null 2>&1 && sleep 3; podman rm -f $NAME >/dev/null 2>&1; }  # bag closed properly
case "$1" in
  stop) close; ./detect.sh $SIM stop; exit ;;
  log) exec podman logs -f $NAME ;;
esac
IMG=tbgui-pc:$(sha256sum Containerfile | cut -c1-12)  # a changed Containerfile builds a new image by itself
podman image exists $IMG || podman build -t $IMG -f Containerfile . || exit 1
close
mkdir -p $BAGS
# Fast DDS, UDPv4 as on the robot. NET: talk to the robot's Pi only, never straight to the Create 3 (it is on the Wi-Fi
# too, and a dozen Nav2 nodes discovering it overloaded it until it restarted)
podman run -d --name $NAME --network host --ipc host -e ROS_DOMAIN_ID=$DOMAIN -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 $NET \
  -e BAG_KEEP -e BAG_CAMERA -v "$PWD":/pc:ro,z -v $BAGS:/bags:z $IMG bash -c "source /opt/ros/jazzy/setup.bash &&
    (python3 /pc/slam_relay.py &) && (python3 /pc/record.py &) &&
    python3 /pc/nav2_params.py /tmp/nav2.yaml &&
    (ros2 launch nav2_bringup navigation_launch.py params_file:=/tmp/nav2.yaml use_sim_time:=false autostart:=true &) &&
    exec ros2 launch slam_toolbox online_async_launch.py slam_params_file:=/pc/slam_params.yaml autostart:=true" >/dev/null &&
  echo "SLAM + Nav2 + recorder ($BAGS) running as $NAME on ROS domain $DOMAIN (log: pc/slam.sh $([ $DOMAIN = 42 ] && echo "sim ")log)"
[ -n "$NO_DETECT" ] || ./detect.sh $SIM  # NO_DETECT=1: without it. The PC's bigger YOLO, its own container (first start builds it: ~10 min)

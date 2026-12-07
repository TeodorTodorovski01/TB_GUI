#!/bin/bash
# A bigger YOLO for the robot's camera on this PC (pc/detect.py), its own container (tbnn; the simulator's: tbnn-sim).
#   pc/detect.sh [sim] [stop|log]    (pc/slam.sh starts it too). First start builds the image: ~10 min, ~1.5 GB download.
cd "$(dirname "$0")" || exit 1
NAME=tbnn DOMAIN=0 ROBOT=${TB_ROBOT:-192.168.110.160}
NET="-e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -e ROS_STATIC_PEERS=$ROBOT"  # the Pi only, not the Create 3 (see slam.sh)
[ "$1" = sim ] && { NAME=tbnn-sim DOMAIN=42 ROBOT=localhost NET=; shift; }
case "$1" in
  stop) podman rm -f $NAME >/dev/null 2>&1; echo stopped; exit ;;
  log) exec podman logs -f $NAME ;;
esac
IMG=tbgui-nn:$(sha256sum nn/Containerfile | cut -c1-12)
podman image exists $IMG || podman build -t $IMG -f nn/Containerfile nn || exit 1
podman rm -f $NAME >/dev/null 2>&1
podman run -d --name $NAME --network host --ipc host -e ROS_DOMAIN_ID=$DOMAIN -e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 $NET \
  -e TB_ROBOT=$ROBOT -e DETECT_HZ -e DETECT_THREADS -v "$PWD":/pc:ro,z $IMG bash -c "source /opt/ros/jazzy/setup.bash && exec python3 /pc/detect.py" >/dev/null &&
  echo "YOLO running as $NAME on ROS domain $DOMAIN, camera from $ROBOT"

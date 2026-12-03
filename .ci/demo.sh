#!/bin/bash
# The web UI on this PC with a simulated robot (.ci/demo_robot.py: drivable base, LiDAR room, IR, ray-cast camera with
# an orange ball in the calibration square, battery, dock). Open http://localhost:8000 and /drive.
#   .ci/demo.sh        start (or restart with the current code)       .ci/demo.sh stop
#   DEMO_DRIFT=1 .ci/demo.sh: odometry drifts like the real robot's;  pc/slam.sh sim: SLAM for it on this PC
cd "$(dirname "$0")/.." || exit 1
podman rm -f tbui tbdemo >/dev/null 2>&1
[ "$1" = stop ] && exit 0
W=$(mktemp -d /tmp/tbdemo.XXXX); git ls-files | grep -v '^\.ci\|^test' | tar -cT - | tar -x -C "$W"
echo "$(git rev-parse --abbrev-ref HEAD) @ $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- . || echo '*') (PC demo)" > "$W/version.txt"
E="-e FASTDDS_BUILTIN_TRANSPORTS=UDPv4 -e ROS_DOMAIN_ID=42"
podman run -d --name tbdemo --network host --ipc host $E -e DEMO_DRIFT=${DEMO_DRIFT:-0} -v "$PWD/.ci":/d:z tbgui-test \
  bash -c "source /opt/ros/jazzy/setup.bash && python3 /d/demo_robot.py" >/dev/null
podman run -d --name tbui --network host --ipc host $E -v "$W":/home/ubuntu/webui:z tbgui-test \
  bash -c "cd /home/ubuntu/webui && source /opt/ros/jazzy/setup.bash && python3 -X faulthandler server.py" >/dev/null
for i in $(seq 20); do curl -s -m2 localhost:8000/api/info | grep -q status && { echo "up: http://localhost:8000  (stop: .ci/demo.sh stop)"; exit 0; }; sleep 2; done
echo "not up - podman logs tbui"; exit 1

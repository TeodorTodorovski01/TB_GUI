#!/bin/bash
# Neural net on the OAK-D Pro's own chip (YOLOv4-tiny COCO via depthai_ros_driver) instead of the Pi CPU.
# Run on the robot:  ./setup_oakd_nn.sh            show what would change (nothing is written)
#                    sudo ./setup_oakd_nn.sh --apply   write oakd_pro.yaml (backup first), restart turtlebot4, check
#                    sudo ./setup_oakd_nn.sh --revert  put the backup back, restart turtlebot4
#                    ./setup_oakd_nn.sh --check    is /oakd/nn/detections publishing?
# server.py needs no change: NN mode uses the camera's detections when they arrive, the CPU net otherwise.
set -e
F=/opt/ros/jazzy/share/turtlebot4_bringup/config/oakd_pro.yaml
BAK=$F.before-nn
TOPIC=/oakd/nn/detections
source /opt/ros/jazzy/setup.bash
export FASTDDS_BUILTIN_TRANSPORTS=UDPv4  # as start.sh: shared memory delivers nothing on this Pi

check() {
  echo "waiting for $TOPIC (camera restart can take ~1 min)..."
  for i in $(seq 24); do
    r=$(timeout 5 ros2 topic hz $TOPIC 2>/dev/null | grep -m1 average) && [ -n "$r" ] && break
  done
  if [ -n "$r" ]; then echo "$TOPIC $r"; else
    echo "NO $TOPIC. Topics with 'nn':"; ros2 topic list | grep -i nn || true
    echo "camera log: journalctl -u turtlebot4 --since '-3 min' | grep -i -E 'nn|blob|error'"; exit 1; fi
  echo "one detection (hold an object in front of the camera; class_id = COCO-80 index, 32 = sports ball):"
  timeout 5 ros2 topic echo --once $TOPIC 2>/dev/null | grep -E -m6 'class_id|score|x:|size_' || echo "(none in 5 s)"
  echo "camera preview should still be ~15/s:"; timeout 6 ros2 topic hz /oakd/rgb/preview/image_raw | grep -m1 average || true
  echo "odometry comes back after the restart within a few minutes: ros2 topic hz /odom"
}

case "$1" in
  --check) check; exit ;;
  --revert)
    [ "$(id -u)" = 0 ] || exec sudo "$0" "$@"
    [ -f "$BAK" ] || { echo "no backup $BAK - nothing to revert"; exit 1; }
    cp "$BAK" "$F" && echo "restored $F" && systemctl restart turtlebot4 && echo "turtlebot4 restarting"; exit ;;
esac

# the model: depthai_ros_driver's yolo.json loads it from the depthai_examples package
SHARE=/opt/ros/jazzy/share
BLOB=yolov4_tiny_coco_416x416_openvino_2021.4_6shave_bgr.blob
CFG=depthai_ros_driver/yolo
if [ ! -f $SHARE/depthai_examples/resources/$BLOB ]; then
  FOUND=$(find / -name "$BLOB" -not -path "/proc/*" 2>/dev/null | head -1)
  if [ -z "$FOUND" ]; then
    echo "model $BLOB not found. Install it:  sudo apt install ros-jazzy-depthai-examples   (then run this again)"
    echo "Without it the camera driver fails to start, so nothing was changed."; exit 1
  fi
  # copy yolo.json, pointing at the blob where it is
  CFG=/home/ubuntu/webui/models/oakd_yolo.json
  python3 - "$SHARE/depthai_ros_driver/config/nn/yolo.json" "$FOUND" "$CFG" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1])); c['model'] = {'model_name': sys.argv[2], 'zoo': 'path'}
json.dump(c, open(sys.argv[3], 'w'), indent=2)
EOF
  echo "model at $FOUND -> config $CFG"
fi

NEW=$(mktemp)
python3 - "$F" "$NEW" "$CFG" <<'EOF'
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]))
p = next(iter(d.values()))['ros__parameters']  # one node (/oakd)
p.setdefault('camera', {})['i_nn_type'] = 'rgb'  # 2D detections from the RGB preview (no depth needed)
p.setdefault('nn', {})['i_nn_config_path'] = sys.argv[3]
yaml.safe_dump(d, open(sys.argv[2], 'w'), sort_keys=False)
EOF
echo "changes to $F:"; diff <(python3 -c "import sys,yaml;print(yaml.safe_dump(yaml.safe_load(open(sys.argv[1])),sort_keys=False))" "$F") "$NEW" || true
if [ "$1" != "--apply" ]; then echo "dry run - nothing written. sudo $0 --apply to do it."; rm -f "$NEW"; exit; fi
[ "$(id -u)" = 0 ] || exec sudo "$0" "$@"
[ -f "$BAK" ] || cp "$F" "$BAK"
install -m 644 "$NEW" "$F"; rm -f "$NEW"
echo "written (backup $BAK). Restarting turtlebot4 (camera, LiDAR, base bridge)..."
systemctl restart turtlebot4
check

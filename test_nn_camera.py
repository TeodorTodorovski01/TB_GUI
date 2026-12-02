"""OAK-D on-camera detections -> the CPU net's format (vision_msgs Detection2DArray as depthai_ros_driver sends it:
YOLO COCO-80 label index as class_id, boxes in 416x416 NN-input pixels). Needs ROS (vision_msgs)."""
import numpy as np
import cv2
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose
import nn

assert len(nn.COCO80) == 80
assert [nn.LABELS[nn.COCO80[i]] for i in (0, 32, 47, 49, 79)] == ['person', 'sports ball', 'apple', 'orange', 'toothbrush']


def det(k, score, cx, cy, w, h):
    d = Detection2D()
    r = ObjectHypothesisWithPose()
    r.hypothesis.class_id, r.hypothesis.score = str(k), score
    d.results.append(r)
    d.bbox.center.position.x, d.bbox.center.position.y, d.bbox.size_x, d.bbox.size_y = cx, cy, w, h
    return d


# ball in the middle (416 px space) -> 250 px preview; too unsure, unknown class and empty results are skipped
m = Detection2DArray(detections=[det(32, 0.8, 208.0, 208.0, 104.0, 52.0), det(49, 0.1, 10.0, 10.0, 4.0, 4.0),
                                 det(200, 0.9, 10.0, 10.0, 4.0, 4.0), Detection2D()])
d = nn.from_camera(m, 250, 250)
assert len(d) == 1 and d[0][0] == 37 and abs(d[0][1] - 0.8) < 1e-6 and d[0][2] == (93, 109, 62, 31), d

# a camera detection of an orange ball works with a target learned from it, like the CPU net's
img = np.full((250, 250, 3), 90, np.uint8)
cv2.circle(img, (125, 125), 30, (0, 140, 255), -1)
dets = nn.from_camera(Detection2DArray(detections=[det(32, 0.9, 208.0, 208.0, 106.0, 106.0)]), 250, 250)
t = nn.learn([img] * 4, [dets] * 4)
assert t['cls'] == [37], t
b = nn.blobs(img, t, dets, dict(nn.DEFAULTS))
assert len(b) == 1 and b[0][3], b

# server: fresh camera detections are used and the CPU net is not run; stale ones -> CPU fallback
import time, rclpy, server
rclpy.init()
bot = server.Bot()
cpu = []
nn.detect = lambda f, conf=nn.LEARN_CONF: cpu.append(1) or []
bot.det_mode, bot.nnt, bot.frame, bot.searching = 'nn', {**t, 'cfg': dict(nn.DEFAULTS)}, img, True
bot.camnn = (time.monotonic(), Detection2DArray(detections=[det(32, 0.9, 208.0, 208.0, 106.0, 106.0)]))
time.sleep(0.5)
assert bot.nn_src == 'camera' and not cpu and bot.nnb[1] and bot.nnb[1][0][3], (cpu, bot.nnb)
bot.camnn = (time.monotonic() - 2.0, bot.camnn[1])  # camera stopped sending
time.sleep(0.5)
assert bot.nn_src == 'cpu' and cpu, 'CPU fallback did not run'
bot.searching = False
print('ok')

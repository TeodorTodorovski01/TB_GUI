"""Neural-net detection on the CPU: SSD MobileNet v3 (COCO, 80 everyday objects) through OpenCV's dnn module.
Calibration learns which COCO class(es) the object is and its colour mix, so 'my orange ball' wins over other balls."""
import os
import threading
import cv2
import numpy as np

DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
# COCO ids as this model outputs them (1-based, with gaps); '' = unused id
LABELS = ['', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light',
          'fire hydrant', '', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
          'elephant', 'bear', 'zebra', 'giraffe', '', 'backpack', 'umbrella', '', '', 'handbag', 'tie', 'suitcase',
          'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard',
          'surfboard', 'tennis racket', 'bottle', '', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana',
          'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
          'potted plant', 'bed', '', 'dining table', '', '', 'toilet', '', 'tv', 'laptop', 'mouse', 'remote',
          'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', '', 'book', 'clock',
          'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']
COCO80 = [k for k, l in enumerate(LABELS) if l]  # 80-class COCO order (YOLO) -> the ids above
DEFAULTS = {'min_conf': 0.4, 'match': 0.35, 'stop_size': 6.0}
LEARN_CONF = 0.2  # calibration accepts weaker detections: the object is known to be in the box

_lock = threading.Lock()  # one cv2.dnn net is not safe to call from two threads
PB, PBTXT = os.path.join(DIR, 'ssd_mobilenet_v3.pb'), os.path.join(DIR, 'ssd_mobilenet_v3.pbtxt')
ok = os.path.exists(PB) and os.path.exists(PBTXT)
_net = None  # loaded on first use: ~50 MB that colour mode never needs


def _model():
    global _net
    if _net is None:
        cv2.setNumThreads(2)  # leave 2 of the Pi's 4 cores to ROS, LiDAR and the web server
        _net = cv2.dnn_DetectionModel(PB, PBTXT)
        _net.setInputSize(320, 320)
        _net.setInputScale(1 / 127.5)
        _net.setInputMean((127.5, 127.5, 127.5))
        _net.setInputSwapRB(True)
    return _net


def detect(bgr, conf=LEARN_CONF):
    """[(class_id, score, (x, y, w, h)), ...] ~0.3 s on the Pi 4."""
    with _lock:
        c, s, b = _model().detect(bgr, conf)
    return [(int(k), float(v), tuple(int(n) for n in r)) for k, v, r in zip(np.array(c).flatten(), np.array(s).flatten(), b)]


def hist(bgr, box):
    """Colour mix (hue x saturation histogram) of the middle of a box; 1-D list so it saves as JSON."""
    x, y, w, h = box
    roi = bgr[max(0, y + h // 5):y + h - h // 5, max(0, x + w // 5):x + w - w // 5]
    if roi.size == 0:
        return None
    hs = cv2.calcHist([cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(hs, None, 1, 0, cv2.NORM_L1).flatten().tolist()


def similar(a, b):
    """0..1, 1 = same colour mix."""
    return 1 - cv2.compareHist(np.float32(a), np.float32(b), cv2.HISTCMP_BHATTACHARYYA)


def learn(frames, dets_per_frame, centres=None):
    """From the calibration shots (and NN detections on each): {'cls': [ids], 'hist': [...]} or an error string.
    Each shot needs a detection over the green square's centre (centres: per shot, x, y fractions; default the middle)."""
    votes, hists = {}, []
    for i, (f, dets) in enumerate(zip(frames, dets_per_frame)):
        H, W = f.shape[:2]
        cx, cy = (W * centres[i][0], H * centres[i][1]) if centres else (W / 2, H / 2)
        on = [d for d in dets if d[2][0] <= cx <= d[2][0] + d[2][2] and d[2][1] <= cy <= d[2][1] + d[2][3]]
        if not on:
            return 'the neural net sees nothing in the green square - move closer or turn the object'
        k, s, box = max(on, key=lambda d: d[1])
        votes[k] = votes.get(k, 0) + s
        hists.append(np.float32(hist(f, box)))
    # every class with a good share of the votes: SSD often flips between e.g. 'orange' and 'sports ball'
    top = max(votes.values())
    return {'cls': sorted(k for k, v in votes.items() if v >= 0.25 * top), 'hist': np.mean(hists, 0).tolist()}


def blobs(bgr, target, dets, cfg):
    """Same shape as vision.blobs: [(x_err -1..1, area fraction, (x, y, w, h), is_target)], best target first.
    Detections of the learned class: target when the colour mix matches well enough. A class picked from the list
    (hist None, no calibration): every detection of it is a target."""
    H, W = bgr.shape[:2]
    out = []
    for k, s, (x, y, w, h) in dets:
        if k not in target['cls'] or s < cfg['min_conf']:
            continue
        if target.get('hist') is None:
            sim = 1.0
        else:
            hs = hist(bgr, (x, y, w, h))
            sim = similar(hs, target['hist']) if hs else 0.0
        out.append(((x + w / 2) / W * 2 - 1, w * h / (W * H), (x, y, w, h), sim >= cfg['match'], s * sim))
    return [b[:4] for b in sorted(out, key=lambda b: (not b[3], -b[4]))]


def name(target):
    return ' / '.join(LABELS[k] if k < len(LABELS) else str(k) for k in target['cls'])



# OAK-D on-camera net (setup_oakd_nn.sh: depthai_ros_driver yolo.json = YOLOv4-tiny COCO, 416x416 input). The driver
# sends the label index as class_id and boxes in NN-input pixels (preview stretched to it, both square).
CAM_NN_SIZE = 416  # shortcut: from yolo.json's model name; if boxes sit off the object on the robot, check this


def from_camera(msg, w, h, conf=LEARN_CONF):
    """vision_msgs Detection2DArray from the OAK-D -> detect()'s format, boxes scaled to a w x h frame."""
    sx, sy, out = w / CAM_NN_SIZE, h / CAM_NN_SIZE, []
    for d in msg.detections:
        if not d.results or not d.results[0].hypothesis.class_id.isdigit():
            continue
        k, s, b = int(d.results[0].hypothesis.class_id), float(d.results[0].hypothesis.score), d.bbox
        if k < len(COCO80) and s >= conf:
            c = b.center.position
            out.append((COCO80[k], s, (int((c.x - b.size_x / 2) * sx), int((c.y - b.size_y / 2) * sy),
                                       int(b.size_x * sx), int(b.size_y * sy))))
    return out

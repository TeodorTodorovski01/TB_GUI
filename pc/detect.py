"""On the PC: a bigger YOLO (yolov8s at 640, pc/nn/Containerfile) on the robot's camera. Pictures come as JPEG over
HTTP (/api/frame?k=raw, ~5/s: far less Wi-Fi than the raw ROS image); detections go out like the OAK-D chip's
(/pc/nn/detections: COCO80 class ids, boxes in a 416 x 416 frame), and server.py prefers them while they come."""
import os, time, urllib.request
import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose

ROBOT = os.environ.get('TB_ROBOT', '192.168.110.160')
URL = f'http://{ROBOT}:8000/api/frame?k=raw'
CONF, NMS, IN, OUT = 0.25, 0.45, 640, 416  # OUT: the frame server.py's nn.from_camera expects (CAM_NN_SIZE)
HZ = float(os.environ.get('DETECT_HZ', '5'))

opt = ort.SessionOptions()
opt.intra_op_num_threads = int(os.environ.get('DETECT_THREADS', '4'))  # leaves the CPU to SLAM + Nav2
sess = ort.InferenceSession('/model.onnx', opt, providers=['CPUExecutionProvider'])
inp = sess.get_inputs()[0].name


def detect(img):
    """[(class 0-79, score, (x, y, w, h) in img pixels)]."""
    h, w = img.shape[:2]
    s = IN / max(h, w)
    pad = np.full((IN, IN, 3), 114, np.uint8)
    pad[:round(h * s), :round(w * s)] = cv2.resize(img, (round(w * s), round(h * s)))
    x = pad[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    o = sess.run(None, {inp: x})[0][0].T  # 8400 x (4 box + 80 classes)
    k, sc = o[:, 4:].argmax(1), o[:, 4:].max(1)
    ok = sc >= CONF
    b, k, sc = o[ok, :4] / s, k[ok], sc[ok]
    boxes = [[float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)] for cx, cy, bw, bh in b]
    keep = cv2.dnn.NMSBoxes(boxes, sc.tolist(), CONF, NMS) if boxes else []
    return [(int(k[i]), float(sc[i]), boxes[i]) for i in np.array(keep).flatten()]


rclpy.init()
node = Node('pc_detect')
pub = node.create_publisher(Detection2DArray, '/pc/nn/detections', 10)
log = node.get_logger()
log.info(f'YOLO on {URL} at up to {HZ:.0f}/s')
down = False
while rclpy.ok():
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(URL, timeout=2) as r:
            img = cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError('not a picture')
        if down:
            log.info('camera back')
            down = False
    except Exception as e:  # robot away / standby / no picture yet
        if not down:
            log.warn(f'no picture from the robot ({e}) - retrying')
            down = True
        time.sleep(1.0)
        continue
    h, w = img.shape[:2]
    m = Detection2DArray()
    m.header.stamp, m.header.frame_id = node.get_clock().now().to_msg(), 'oakd_rgb_camera_optical_frame'
    for k, sc, (x, y, bw, bh) in detect(img):
        d = Detection2D()
        d.bbox.center.position.x, d.bbox.center.position.y = (x + bw / 2) * OUT / w, (y + bh / 2) * OUT / h
        d.bbox.size_x, d.bbox.size_y = bw * OUT / w, bh * OUT / h
        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id, hyp.hypothesis.score = str(k), sc
        d.results.append(hyp)
        m.detections.append(d)
    pub.publish(m)
    time.sleep(max(0.0, 1.0 / HZ - (time.monotonic() - t0)))

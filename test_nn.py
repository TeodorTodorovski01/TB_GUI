"""NN mode logic with made-up detections (no camera needed); last part runs the real model once."""
import cv2
import numpy as np
import nn

ORANGE, BLUE = (0, 140, 255), (255, 80, 0)
def frame(*balls):  # balls: (cx, color)
    img = np.full((250, 250, 3), 90, np.uint8)
    for cx, col in balls:
        cv2.circle(img, (cx, 125), 30, col, -1)
    return img
box = lambda cx: (cx - 32, 93, 64, 64)
BALL, ORANGE_FRUIT, CUP = 37, 55, 47

# calibrate: 4 shots of an orange ball; the net says 'sports ball' 3x (2.1) and 'orange' once (0.6 >= 25% of 2.1)
shots = [frame((125, ORANGE))] * 4
dets = [[(BALL, 0.7, box(125)), (CUP, 0.6, (0, 0, 40, 40))]] * 3 + [[(ORANGE_FRUIT, 0.6, box(125))]]
t = nn.learn(shots, dets)
assert t['cls'] == [BALL, ORANGE_FRUIT], t  # both kept: the net flips between them
assert nn.name(t) == 'sports ball / orange'
# a shot where nothing covers the middle is refused
assert isinstance(nn.learn(shots[:1], [[(CUP, 0.9, (0, 0, 40, 40))]]), str)
# search: orange ball on the right + blue ball on the left -> the orange one is the target, blue is 'wrong colours'
cfg = dict(nn.DEFAULTS)
img = frame((200, ORANGE), (50, BLUE))
b = nn.blobs(img, t, [(BALL, 0.6, box(50)), (BALL, 0.5, box(200)), (CUP, 0.9, box(125))], cfg)
assert len(b) == 2 and b[0][3] and b[0][0] > 0.4 and not b[1][3], b
# colour match off -> both balls count as targets; the better colour match still ranks first
b = nn.blobs(img, t, [(BALL, 0.6, box(50)), (BALL, 0.5, box(200))], {**cfg, 'match': 0.0})
assert b[0][3] and b[1][3] and b[0][0] > 0, b
# too unsure -> ignored
assert nn.blobs(img, t, [(BALL, 0.3, box(200))], cfg) == []
# real model loads and runs (output on a synthetic picture doesn't matter)
assert nn.ok, 'model files missing in models/'
assert isinstance(nn.detect(img), list)
print('ok')

import cv2
import numpy as np
import vision


def scene(bgr, cx, cy=125, r=40):
    img = np.full((250, 250, 3), 90, np.uint8)  # gray background
    cv2.circle(img, (cx, cy), r, bgr, -1)
    return img


for name, color in [('orange', (0, 140, 255)), ('red', (20, 0, 230)), ('red2', (0, 10, 230))]:
    # 4 shots with the object in the box, slightly different brightness
    shots = [vision.crop_box(scene(tuple(int(c * k) for c in color), 125)) for k in (1.0, 0.9, 0.8, 0.95)]
    ranges = vision.hsv_range(shots)
    hit = vision.detect(scene(color, 200), ranges)
    assert hit and hit[0] > 0.5, (name, ranges, hit)            # object on the right
    assert vision.detect(scene((255, 0, 0), 200), ranges) is None, name  # blue ball is ignored
    assert vision.detect(np.full((250, 250, 3), 90, np.uint8), ranges) is None, name
# red that straddles hue 0/180 -> needs two hue ranges
ranges = vision.hsv_range([vision.crop_box(scene(c, 125)) for c in [(20, 0, 230), (0, 10, 230)] * 2])
assert len(ranges) == 2, ranges
assert vision.detect(scene((20, 0, 230), 50), ranges)[0] < -0.5
assert vision.detect(scene((0, 10, 230), 50), ranges)[0] < -0.5
# real case that broke v1: ball smaller than the box, warm-white wall around it -> wall must not match
wall = lambda: np.full((250, 250, 3), (215, 228, 240), np.uint8)  # slightly warm white (BGR), low saturation
def on_wall(color, cx, r=22):
    img = wall(); cv2.circle(img, (cx, 125), r, color, -1); return img
ranges = vision.hsv_range([vision.crop_box(on_wall((20, 30, 200), 125)) for _ in range(4)])
assert all(lo[1] >= vision.MIN_S for lo, _ in ranges), ranges
assert vision.detect(wall(), ranges) is None, ranges
assert vision.detect(on_wall((20, 30, 200), 60), ranges)[0] < -0.3
# shape: learn a red ball (4 sizes), then same-colour square / bar must be rejected, ball accepted
RED = (20, 30, 200)
frames = [on_wall(RED, 125, r) for r in (35, 45, 55, 40)]
ranges = vision.hsv_range([vision.crop_box(f) for f in frames])
shape = vision.learn_shape(frames, ranges)
assert shape, 'shape not learned'
def with_rect(w, h, angle=0):
    img = wall(); box = cv2.boxPoints(((180, 125), (w, h), angle)).astype(np.int32)
    cv2.fillPoly(img, [box], RED); return img
assert vision.detect(on_wall(RED, 70, 30), ranges, shape), 'ball rejected'
assert vision.detect(with_rect(60, 60), ranges, shape) is None, 'square accepted'
assert vision.detect(with_rect(60, 60, 30), ranges, shape) is None, 'rotated square accepted'
assert vision.detect(with_rect(110, 25), ranges, shape) is None, 'bar accepted'
assert vision.detect(with_rect(60, 60), ranges) is not None  # without shape: colour only, square passes
# ball + square in view: the ball is the target even though the square is bigger
img = with_rect(80, 80); cv2.circle(img, (50, 125), 25, RED, -1)
assert vision.detect(img, ranges, shape)[0] < -0.4
# object cut off by the frame edge in every shot -> no shape, colour still works
assert vision.learn_shape([on_wall(RED, 125, 140)], ranges) is None
# UI settings <-> ranges: plain band, both red-wrap layouts
for r in ([([10, 60, 40], [30, 255, 255])],
          [([0, 60, 40], [8, 255, 255]), ([170, 60, 40], [179, 255, 255])],
          [([172, 60, 40], [179, 255, 255]), ([0, 60, 40], [6, 255, 255])]):
    c = vision.to_cfg(r)
    assert vision.to_cfg(vision.to_ranges(c)) == c, (r, c)
    assert (c['h_from'] > c['h_to']) == (len(r) == 2), c
# looser shape tolerance lets the square through
assert vision.detect(with_rect(60, 60), ranges, shape, tol=0.3) is None
assert vision.detect(with_rect(60, 60), ranges, shape, tol=3.0) is not None
# grey object -> no colour to learn
assert vision.hsv_range([vision.crop_box(on_wall((128, 128, 128), 125, 40))]) is None
print('ok')

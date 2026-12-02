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
print('ok')

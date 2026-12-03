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
# --- light adaptation
# dark room (auto exposure maxed out): whole picture at 40 % -> calibrated brightness band misses the ball,
# scaling it by brightness now / at calibration finds it again
frames = [on_wall(RED, 125, 40) for _ in range(4)]
c = vision.to_cfg(vision.hsv_range([vision.crop_box(f) for f in frames]))
ref = vision.brightness(frames[0])
dark = (on_wall(RED, 60, 30) * 0.4).astype(np.uint8)
assert vision.detect(dark, vision.to_ranges(c)) is None, 'test needs the dark ball to fail unadapted'
k = vision.brightness(dark) / ref
assert 0.3 < k < 0.5, k
assert vision.detect(dark, vision.to_ranges(c, k))[0] < -0.3, 'not found in the dark'
assert vision.detect((wall() * 0.4).astype(np.uint8), vision.to_ranges(c, k)) is None, 'dark wall matched'
# washed out (k > 1): colour-strength minimum drops, but not to where white walls match
assert vision.to_ranges(c, 2.0)[0][0][1] >= 45 and vision.detect(wall(), vision.to_ranges(c, 2.0)) is None
assert vision.to_cfg(vision.to_ranges(c, 1.0)) == c
# colour cast: calibrated orange under neutral light, searched under a bluish lamp (B x1.3, R x0.7) -> hue moves
# out of the band; the grey-world fix (walls are grey) brings it back
OR = (40, 140, 240)
neutral = lambda cx: (lambda img: (cv2.circle(img, (cx, 125), 30, OR, -1), img)[1])(np.full((250, 250, 3), 150, np.uint8))
r = vision.hsv_range([vision.crop_box(neutral(125)) for _ in range(4)])
cast = lambda img: cv2.transform(img, np.diag([1.3, 1.0, 0.7]).astype(np.float32))
assert vision.detect(cast(neutral(200)), r) is None, 'test needs the cast to break detection'
light = vision.Light()
for _ in range(100):  # ~3 s of frames
    light.update(cast(neutral(200)))
fixed = light.apply(cast(neutral(200)))
assert np.ptp(fixed[5, 5].astype(int)) <= 6, fixed[5, 5]  # wall grey again
assert vision.detect(fixed, r)[0] > 0.4, 'not found after the colour fix'
# a close-up that fills the view (little grey) must not drag the colour fix around
before = light.gain.copy()
light.update(np.full((250, 250, 3), OR, np.uint8))
assert np.allclose(light.gain, before)
print('ok')
# moved / resized calibration box (index.html W A S D, Q E): crops there, shape learnt from the object under its centre
f = np.zeros((250, 250, 3), np.uint8); f[:] = (120, 120, 120); cv2.circle(f, (80, 50), 20, (20, 30, 220), -1)
c = vision.crop_box(f, (0.32, 0.2, 0.1))
assert c.shape[:2] == (25, 25) and (c == (20, 30, 220)).all(axis=2).all(), 'off-centre box crops the object'
assert vision.crop_box(f).shape[:2] == (62, 62)  # default: centre 25 %
r = vision.hsv_range([c] * 4)
assert r is not None and vision.learn_shape([f] * 4, r, [(0.32, 0.2)] * 4) and vision.learn_shape([f] * 4, r) is None
print('calibration box ok')

import cv2
import numpy as np

BOX = 0.25  # default calibration box: centre 25% of width/height (index.html moves / resizes it: W A S D, Q E)


def crop_box(bgr, box=(0.5, 0.5, BOX)):
    """box = (centre x, centre y, size) as fractions of the picture."""
    h, w = bgr.shape[:2]
    cx, cy, s = box
    x0, y0 = int(w * (cx - s / 2)), int(h * (cy - s / 2))
    return bgr[max(0, y0):y0 + int(h * s), max(0, x0):x0 + int(w * s)]


MIN_S = 60  # pixels below this saturation are grey/white/black: background, glare, shadow - never the target


def brightness(bgr):
    """Scene brightness: median V of the picture."""
    return float(np.median(cv2.cvtColor(bgr[::4, ::4], cv2.COLOR_BGR2HSV)[..., 2]))


class Light:
    """What auto exposure / auto white balance did to the picture, measured from the picture itself (the OAK-D
    driver doesn't publish exposure or ISO), smoothed over ~1 s:
    - colour cast: the least coloured surfaces (walls, floor) should come out grey; gains that make them grey go on
      every frame (grey-world white balance), so a lamp's colour or a white-balance jump doesn't move the hue
    - brightness: the scene's median V, compared with calibration to scale the brightness thresholds"""
    RATE = 0.1  # per frame; server.py uses 15 frames a second -> ~1 s to settle

    def __init__(self):
        self.gain, self.bright = np.ones(3, np.float32), None

    def update(self, bgr):
        sm = bgr[::4, ::4]
        hsv = cv2.cvtColor(self.apply(sm), cv2.COLOR_BGR2HSV).reshape(-1, 3)  # judged after the current fix
        ok = (hsv[:, 2] > 40) & (hsv[:, 2] < 245)  # not too dark, not clipped
        if ok.mean() > 0.3:
            # grey = the least coloured 30 % of the picture (a fixed cut-off misses walls under a strong lamp cast);
            # if even those are strongly coloured it's a close-up of the object: leave the fix alone
            cut = np.percentile(hsv[ok, 1], 30)
            if cut < 130:
                m = sm.reshape(-1, 3)[ok & (hsv[:, 1] <= cut)].astype(np.float32).mean(0) + 1
                self.gain += self.RATE * (np.clip(m.mean() / m, 0.6, 1.6) - self.gain)
        b = float(np.median(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[..., 2]))
        self.bright = b if self.bright is None else self.bright + self.RATE * (b - self.bright)

    def apply(self, bgr):
        return cv2.transform(bgr, np.diag(self.gain))  # uint8 in, saturating uint8 out


def hsv_range(samples):
    """samples: list of BGR box crops -> list of (lo, hi) HSV ranges (red wraps hue 0/180, so maybe two),
    or None if the box holds no clearly coloured object."""
    inner = lambda s: s[s.shape[0] // 5:-(s.shape[0] // 5), s.shape[1] // 5:-(s.shape[1] // 5)]  # skip box edges
    px = np.concatenate([cv2.cvtColor(inner(s), cv2.COLOR_BGR2HSV).reshape(-1, 3) for s in samples]).astype(int)
    px = px[px[:, 1] >= MIN_S]
    if len(px) < 0.2 * sum(inner(s).shape[0] * inner(s).shape[1] for s in samples):
        return None
    # dominant hue = peak of the circular hue histogram; keep only pixels near it (drops coloured background)
    hist = np.bincount(px[:, 0], minlength=180)
    peak = int(np.argmax(np.convolve(np.r_[hist[-5:], hist, hist[:5]], np.ones(11), 'valid')))
    d = (px[:, 0] - peak + 90) % 180 - 90  # signed hue distance to the peak
    px, d = px[np.abs(d) <= 15], d[np.abs(d) <= 15]
    a, b = np.percentile(d, [5, 95])
    a, b = peak + int(a) - 8, peak + int(b) + 8
    sv_lo = [max(MIN_S, int(np.percentile(px[:, 1], 5)) - 30), max(30, int(np.percentile(px[:, 2], 5)) - 50)]
    sv_hi = [255, 255]
    if a < 0:
        hues = [(0, b), (a + 180, 179)]
    elif b > 179:
        hues = [(a, 179), (0, b - 180)]
    else:
        hues = [(a, b)]
    return [([h0] + sv_lo, [h1] + sv_hi) for h0, h1 in hues]


def mask(bgr, ranges):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        m |= cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))


SHAPE_TOL = [0.08, 0.08, 0.08, 0.25]  # slack around what the 4 shots showed (x the UI tolerance); last one is relative


def to_cfg(ranges):
    """hsv_range() output -> editable colour settings. h_from > h_to means the hue band wraps through 0 (red)."""
    (lo, hi), *rest = ranges
    h_from, h_to = (lo[0], hi[0]) if not rest else (lo[0], rest[0][1][0]) if lo[0] > 0 else (rest[0][0][0], hi[0])
    return {'h_from': h_from, 'h_to': h_to, 's_min': lo[1], 's_max': hi[1], 'v_min': lo[2], 'v_max': hi[2]}


def to_ranges(c, k=1.0):
    """k = scene brightness now / at calibration. The object gets brighter and darker with the scene, so the
    brightness band scales with k; a brighter (washed-out) picture also has weaker colours, so the colour-strength
    minimum drops with it (never below ~45 or white walls come back). k = 1: settings as they are."""
    v = lambda x: x if x >= 255 else int(min(255, round(x * k)))
    s_min = c['s_min'] if k <= 1 else max(min(c['s_min'], 45), int(round(c['s_min'] / k)))
    lo, hi = [s_min, v(c['v_min'])], [c['s_max'], v(c['v_max'])]
    if c['h_from'] <= c['h_to']:
        return [([c['h_from']] + lo, [c['h_to']] + hi)]
    return [([c['h_from']] + lo, [179] + hi), ([0] + lo, [c['h_to']] + hi)]


def features(c):
    """Size/rotation independent shape: [roundness of hull, fill of rotated rect, solidity, elongation]."""
    a, hull = cv2.contourArea(c), cv2.convexHull(c)
    ha, hp = cv2.contourArea(hull), cv2.arcLength(hull, True)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return [4 * np.pi * ha / hp ** 2 if hp else 0, a / (w * h) if w * h else 0,
            a / ha if ha else 0, max(w, h) / max(min(w, h), 1)]


def learn_shape(frames, ranges, centres=None):
    """Shape limits from the object in the calibration box, or None if it was never fully in view.
    centres: the box centre (x, y fractions) of each shot; default the middle."""
    fs = []
    for i, f in enumerate(frames):
        H, W = f.shape[:2]
        cx, cy = centres[i] if centres else (0.5, 0.5)
        for c in cv2.findContours(mask(f, ranges), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if cv2.pointPolygonTest(c, (W * cx, H * cy), False) >= 0 and x > 0 and y > 0 and x + w < W and y + h < H:
                fs.append(features(c))
    if not fs:
        return None
    return {'lo': np.min(fs, 0).tolist(), 'hi': np.max(fs, 0).tolist()}  # raw; slack is added at check time


def blobs(bgr, ranges, shape=None, min_frac=0.002, tol=1.0):
    """Every colour blob above min_frac, biggest first: (x offset -1..+1, area fraction, (x, y, w, h), shape_ok)."""
    m = mask(bgr, ranges)
    H, W = m.shape
    out = []
    if shape:
        slack = np.array(SHAPE_TOL) * tol * [1, 1, 1, shape['hi'][3]]
        lo, hi = np.array(shape['lo']) - slack, np.array(shape['hi']) + slack
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c) / m.size
        if area < min_frac:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cut = x == 0 or y == 0 or x + w >= W or y + h >= H
        # shortcut: blobs cut by the frame edge skip the shape check (outline is incomplete); add a stricter rule if edges give false hits
        ok = shape is None or cut or bool(np.all((lo <= features(c)) & (features(c) <= hi)))
        out.append(((x + w / 2) / W * 2 - 1, area, (x, y, w, h), ok))
    return sorted(out, key=lambda b: -b[1])


def detect(bgr, ranges, shape=None, min_frac=0.002, tol=1.0):
    """-> (x offset -1 left .. +1 right, area fraction, (x, y, w, h)) of the biggest blob with the right shape, or None."""
    return next((b[:3] for b in blobs(bgr, ranges, shape, min_frac, tol) if b[3]), None)

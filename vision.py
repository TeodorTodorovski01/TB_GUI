import cv2
import numpy as np

BOX = 0.25  # calibration box = center 25% of width/height (index.html draws the same box)


def crop_box(bgr):
    h, w = bgr.shape[:2]
    y0, x0 = int(h * (1 - BOX) / 2), int(w * (1 - BOX) / 2)
    return bgr[y0:h - y0, x0:w - x0]


MIN_S = 60  # pixels below this saturation are grey/white/black: background, glare, shadow - never the target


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


SHAPE_TOL = [0.08, 0.08, 0.08, 0.25]  # slack added around what the 4 shots showed; last one is relative


def features(c):
    """Size/rotation independent shape: [roundness of hull, fill of rotated rect, solidity, elongation]."""
    a, hull = cv2.contourArea(c), cv2.convexHull(c)
    ha, hp = cv2.contourArea(hull), cv2.arcLength(hull, True)
    (_, _), (w, h), _ = cv2.minAreaRect(c)
    return [4 * np.pi * ha / hp ** 2 if hp else 0, a / (w * h) if w * h else 0,
            a / ha if ha else 0, max(w, h) / max(min(w, h), 1)]


def learn_shape(frames, ranges):
    """Shape limits from the object in the calibration box, or None if it was never fully in view."""
    fs = []
    for f in frames:
        H, W = f.shape[:2]
        for c in cv2.findContours(mask(f, ranges), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if cv2.pointPolygonTest(c, (W / 2, H / 2), False) >= 0 and x > 0 and y > 0 and x + w < W and y + h < H:
                fs.append(features(c))
    if not fs:
        return None
    lo, hi = np.min(fs, 0), np.max(fs, 0)
    tol = np.array(SHAPE_TOL) * [1, 1, 1, hi[3]]
    return {'lo': (lo - tol).tolist(), 'hi': (hi + tol).tolist()}


def blobs(bgr, ranges, shape=None, min_frac=0.002):
    """Every colour blob above min_frac, biggest first: (x offset -1..+1, area fraction, (x, y, w, h), shape_ok)."""
    m = mask(bgr, ranges)
    H, W = m.shape
    out = []
    for c in cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        area = cv2.contourArea(c) / m.size
        if area < min_frac:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cut = x == 0 or y == 0 or x + w >= W or y + h >= H
        # shortcut: blobs cut by the frame edge skip the shape check (outline is incomplete); add a stricter rule if edges give false hits
        ok = shape is None or cut or all(l <= v <= u for l, v, u in zip(shape['lo'], features(c), shape['hi']))
        out.append(((x + w / 2) / W * 2 - 1, area, (x, y, w, h), ok))
    return sorted(out, key=lambda b: -b[1])


def detect(bgr, ranges, shape=None, min_frac=0.002):
    """-> (x offset -1 left .. +1 right, area fraction, (x, y, w, h)) of the biggest blob with the right shape, or None."""
    return next((b[:3] for b in blobs(bgr, ranges, shape, min_frac) if b[3]), None)

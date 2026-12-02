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


def detect(bgr, ranges, min_frac=0.002):
    """-> (x offset -1 left .. +1 right, area fraction, (x, y, w, h) box) of the biggest blob, or None."""
    m = mask(bgr, ranges)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c) / m.size
    if area < min_frac:
        return None
    x, y, w, h = cv2.boundingRect(c)
    return (x + w / 2) / m.shape[1] * 2 - 1, area, (x, y, w, h)

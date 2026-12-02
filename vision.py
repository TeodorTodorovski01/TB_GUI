import cv2
import numpy as np

BOX = 0.25  # calibration box = center 25% of width/height (index.html draws the same box)


def crop_box(bgr):
    h, w = bgr.shape[:2]
    y0, x0 = int(h * (1 - BOX) / 2), int(w * (1 - BOX) / 2)
    return bgr[y0:h - y0, x0:w - x0]


def hsv_range(samples):
    """samples: list of BGR crops -> list of (lo, hi) HSV ranges. Red wraps hue 0/180, so it can give two."""
    px = np.concatenate([cv2.cvtColor(s, cv2.COLOR_BGR2HSV).reshape(-1, 3) for s in samples]).astype(int)
    s_lo, s_hi = np.percentile(px[:, 1], [5, 95])
    v_lo, v_hi = np.percentile(px[:, 2], [5, 95])
    # pick the hue frame (raw or shifted by 90) where the hues sit closest together
    a, b, shift = min(((*np.percentile((px[:, 0] + sh) % 180, [5, 95]), sh) for sh in (0, 90)),
                      key=lambda t: t[1] - t[0])
    a, b = int(a - 10 - shift), int(b + 10 - shift)
    sv_lo = [max(0, int(s_lo - 40)), max(0, int(v_lo - 50))]
    sv_hi = [min(255, int(s_hi + 40)), min(255, int(v_hi + 50))]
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

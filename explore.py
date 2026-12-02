"""Simple LiDAR + odometry grid map and 'go where it's open and not visited yet' exploration."""
import math
import cv2
import numpy as np

RES, SIZE = 0.1, 200  # 10 cm cells, 20 x 20 m around the first pose
VIEW, SCALE = 80, 3   # map window: 8 x 8 m around the robot, shown at 240 x 240 px
LEG_MAX = 3.0         # m, longest exploring leg (LiDAR says how far is open, up to this)
HIT, CAP = 3, 15      # a hit adds 3, each scan that sees through the cell takes 1: a wall stays, a person who
                      # walked away is gone after ~2 s of the robot looking there (LiDAR ~8 scans/s)
FREE_INF = 3.0        # m, a beam with no return counts as open this far
MIN_FREE = 0.75       # m, a direction needs this much room (drive stops 0.45 m from things, so legs are >= 0.3 m)


class Map:
    def __init__(self):
        self.hits = np.zeros((SIZE, SIZE), np.uint8)  # LiDAR evidence per cell: + when hit, - when seen through
        self.bumps = np.zeros((SIZE, SIZE), bool)  # bumper / cliff spots: the LiDAR can't see these, so they stay
        self.visited = np.zeros((SIZE, SIZE), bool)
        self.origin = None  # odom (x, y) at the map centre

    def cell(self, x, y):
        if self.origin is None:
            self.origin = (x, y)
        i, j = int((y - self.origin[1]) / RES + SIZE / 2), int((x - self.origin[0]) / RES + SIZE / 2)
        return (i, j) if 0 <= i < SIZE and 0 <= j < SIZE else None

    def update(self, pose, ranges, angle_min, inc, lidar_yaw):
        """pose = (x, y, yaw) in odom; scan angles are in the LiDAR frame, turned lidar_yaw from the robot."""
        x, y, th = pose
        c = self.cell(x, y)
        if c:
            self.visited[max(0, c[0] - 2):c[0] + 3, max(0, c[1] - 2):c[1] + 3] = True
        r = np.asarray(ranges, float)
        a = angle_min + inc * np.arange(len(r)) + lidar_yaw + th
        ok = np.isfinite(r) & (r > 0.15) & (r < 8.0)
        # seen through = free now: every cell a beam crosses before its hit (no return = open for FREE_INF m).
        # Stops 1.5 cells short so a beam grazing a wall doesn't wipe the wall. People who walked off fade out.
        reach = np.where(ok, r - 1.5 * RES, np.where(np.isposinf(r), FREE_INF, 0.0))
        t = np.arange(RES, 8.0, RES / 2)
        on = t[None, :] < reach[:, None]
        self._add(x + (np.cos(a)[:, None] * t)[on], y + (np.sin(a)[:, None] * t)[on], -1)
        self._add(x + r[ok] * np.cos(a[ok]), y + r[ok] * np.sin(a[ok]), HIT)

    def _add(self, xs, ys, d):
        """hits += d once per cell (clamped 0..CAP) for the odom points xs, ys."""
        i = ((ys - self.origin[1]) / RES + SIZE / 2).astype(int)
        j = ((xs - self.origin[0]) / RES + SIZE / 2).astype(int)
        inb = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE)
        m = np.zeros((SIZE, SIZE), bool)
        m[i[inb], j[inb]] = True
        self.hits[m] = np.clip(self.hits[m].astype(int) + d, 0, CAP)

    def walls(self):
        return (self.hits >= 2) | self.bumps

    def mark_ahead(self, pose, d=0.25):
        """Bump / cliff: mark the spot in front of the robot as blocked."""
        x, y, th = pose
        c = self.cell(x + d * math.cos(th), y + d * math.sin(th))
        if c:
            self.bumps[max(0, c[0] - 1):c[0] + 2, max(0, c[1] - 1):c[1] + 2] = True

    def clear(self, p, q, r=2):
        """True if the straight line p -> q (odom x, y) has no obstacle within r cells (robot width)."""
        w = self.walls()
        n = int(math.hypot(q[0] - p[0], q[1] - p[1]) / (RES / 2)) + 1
        for t in np.linspace(0, 1, n):
            c = self.cell(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
            if c and w[max(0, c[0] - r):c[0] + r + 1, max(0, c[1] - r):c[1] + r + 1].any():
                return False
        return True

    def pick_heading(self, pose, open_dist):
        """Direction to explore (rad, robot frame, + = left): the most metres of not-yet-visited ground.
        open_dist(angle) -> free distance in that direction. None if every direction is blocked."""
        x, y, th = pose
        best = None
        for k in range(12):
            a = -math.pi + k * math.pi / 6
            free = min(open_dist(a), LEG_MAX)
            if free < MIN_FREE:
                continue
            cells = [self.cell(x + d * math.cos(th + a), y + d * math.sin(th + a)) for d in np.arange(0.4, free, RES)]
            seen = np.mean([self.visited[c] for c in cells if c] or [1.0])
            # unvisited metres first, a little for open room, a little to keep going forward
            score = free * (1 - seen) + 0.2 * free + (0.2 if abs(a) < 0.6 else 0.0)
            if best is None or score > best[0]:
                best = (score, a)
        return best and best[1]

    def image(self, pose, trail=(), route=()):
        """BGR picture of the 8 x 8 m around the robot: dark = unknown, blue = visited, white = obstacle,
        yellow = breadcrumbs, green = way home while returning."""
        x, y, th = pose
        i, j = self.cell(x, y) or (SIZE // 2, SIZE // 2)
        img = np.full((SIZE, SIZE, 3), 35, np.uint8)
        img[self.visited] = (110, 70, 30)
        img[self.walls()] = (235, 235, 235)
        i0, j0 = min(max(i - VIEW // 2, 0), SIZE - VIEW), min(max(j - VIEW // 2, 0), SIZE - VIEW)
        big = cv2.resize(img[i0:i0 + VIEW, j0:j0 + VIEW][::-1], (VIEW * SCALE, VIEW * SCALE),
                         interpolation=cv2.INTER_NEAREST)
        px, py = (j - j0) * SCALE + 1, (VIEW - 1 - (i - i0)) * SCALE + 1  # rows flipped so +y is up

        def to_px(p):  # odom point -> pixel in this window
            pi, pj = (p[1] - self.origin[1]) / RES + SIZE / 2, (p[0] - self.origin[0]) / RES + SIZE / 2
            return int((pj - j0) * SCALE + 1), int((VIEW - (pi - i0)) * SCALE + 1)
        for p in trail:
            cv2.circle(big, to_px(p), 2, (0, 220, 255), -1)
        pts = [(px, py)] + [to_px(p) for p in route]
        for a, b in zip(pts, pts[1:]):
            cv2.line(big, a, b, (0, 255, 0), 2)
        cv2.circle(big, (px, py), 6, (0, 0, 255), -1)
        cv2.line(big, (px, py), (int(px + 14 * math.cos(th)), int(py - 14 * math.sin(th))), (0, 0, 255), 2)
        return big


    def image_up(self, pose, trail=(), route=(), pts=None, gaps=(), px=500, span=6.0):
        """Driving map: robot in the centre pointing up, span x span m at px x px. pts = live LiDAR points and
        gaps = too-narrow openings [((fwd, left), (fwd, left))], both in the robot frame (m)."""
        x, y, th = pose
        s, c, sn, h = px / span, math.cos(th), math.sin(th), px / 2

        def scr(fwd, left):  # robot frame -> pixel
            return int(h - left * s), int(h - fwd * s)

        def to_px(p):  # odom -> pixel
            dx, dy = p[0] - x, p[1] - y
            return scr(c * dx + sn * dy, -sn * dx + c * dy)
        img = np.full((SIZE, SIZE, 3), 35, np.uint8)
        img[self.visited] = (110, 70, 30)
        img[self.walls()] = (235, 235, 235)
        # grid cell (col j, row i) -> pixel: the same rotation as scr(), written as one affine warp
        cx0 = self.origin[0] - x + (0.5 - SIZE / 2) * RES
        cy0 = self.origin[1] - y + (0.5 - SIZE / 2) * RES
        M = np.float32([[s * sn * RES, -s * c * RES, h + s * sn * cx0 - s * c * cy0],
                        [-s * c * RES, -s * sn * RES, h - s * c * cx0 - s * sn * cy0]])
        big = cv2.warpAffine(img, M, (px, px), flags=cv2.INTER_NEAREST, borderValue=(35, 35, 35))
        for r in (1, 2):  # 1 m / 2 m rings for scale
            cv2.circle(big, (int(h), int(h)), int(r * s), (70, 70, 70), 1)
        for p in trail:
            cv2.circle(big, to_px(p), 3, (0, 220, 255), -1)
        line = [(int(h), int(h))] + [to_px(p) for p in route]
        for a, b in zip(line, line[1:]):
            cv2.line(big, a, b, (0, 255, 0), 2)
        if pts is not None:
            for p in zip(*pts):
                cv2.circle(big, scr(*p), 2, (0, 140, 255), -1)
        for p, q in gaps:
            a, b = scr(*p), scr(*q)
            cv2.line(big, a, b, (0, 0, 255), 3)
            cv2.putText(big, f'{math.dist(p, q) * 100:.0f} cm', ((a[0] + b[0]) // 2 + 4, (a[1] + b[1]) // 2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 255), 1)
        r = int(0.17 * s)  # Create3 is 34 cm across
        cv2.circle(big, (int(h), int(h)), r, (0, 0, 255), 2)
        cv2.line(big, (int(h), int(h)), (int(h), int(h - r - 8)), (0, 0, 255), 3)
        return big


def scan_points(ranges, angle_min, inc, lidar_yaw, lidar_x, max_r=8.0):
    """LiDAR returns in the robot frame: (fwd array, left array), metres."""
    r = np.asarray(ranges, float)
    a = angle_min + inc * np.arange(len(r)) + lidar_yaw
    ok = np.isfinite(r) & (r > 0.15) & (r < max_r)
    return r[ok] * np.cos(a[ok]) + lidar_x, r[ok] * np.sin(a[ok])


def narrow_gaps(ranges, angle_min, inc, lidar_yaw, lidar_x, width, max_r=2.0, deeper=0.3, min_w=0.2):
    """Openings the robot can't fit through: [((fwd, left), (fwd, left))] in the robot frame.
    An opening = the LiDAR sees past two edges: every beam between them goes at least `deeper` m further than
    both edges (or gets no return). Its width = distance between the two edge points; kept if under `width`.
    Slots under min_w (gaps inside one piece of furniture, clutter) are left out: nobody tries those.
    shortcut: width is measured edge to edge, not the true narrowest point; fine for poles, legs, door frames."""
    r = [float(v) for v in ranges]  # plain floats: this loop is ~25x faster than on numpy scalars
    n = len(r)
    ok = lambda v: 0.15 < v < max_r  # NaN compares False
    far = lambda v, lim: v == math.inf or (v > lim and v < math.inf)
    out = []
    for i in range(n):
        if not ok(r[i]):
            continue
        lim = r[i] + deeper
        k = (i + 1) % n
        if not far(r[k], lim):
            continue  # not an edge: the next beam doesn't go past this one
        for _ in range(n // 4):  # look up to 90 deg on for the other edge
            if not far(r[k], lim):
                break
            k = (k + 1) % n
        else:
            continue
        j = k
        if not ok(r[j]) or not all(far(r[(i + m) % n], r[j] + deeper) for m in range(1, (j - i) % n)):
            continue  # far side is no object in range, or a slanted surface rather than a second object
        ai, aj = angle_min + inc * i + lidar_yaw, angle_min + inc * j + lidar_yaw
        p = (r[i] * math.cos(ai) + lidar_x, r[i] * math.sin(ai))
        q = (r[j] * math.cos(aj) + lidar_x, r[j] * math.sin(aj))
        if min_w < math.dist(p, q) < width:
            out.append((p, q))
    return out


class Trail:
    """Breadcrumbs from the undock point: one every STEP m driven."""
    STEP, DOCK_GAP, REACH = 0.3, 0.6, 4.0

    def __init__(self, start=None):
        self.pts = [start] if start else []

    def add(self, x, y, clear=None):
        """New crumb every STEP m. Back near an older crumb (drove a loop / came back): cut the loop, so the trail
        stays the shortest crumb path to the dock (at 30, back near 12 -> trail is 0..12). clear(p, q) -> bool
        stops a cut through a thin wall."""
        if self.pts and math.hypot(x - self.pts[-1][0], y - self.pts[-1][1]) < self.STEP:
            return
        k = next((k for k, p in enumerate(self.pts[:-1]) if math.hypot(x - p[0], y - p[1]) < self.STEP
                  and (clear is None or clear(p, (x, y)))), None)
        if k is None:
            self.pts.append((x, y))
        else:
            self.pts = self.pts[:k + 1]  # new list, not in-place: the web threads read pts while drawing

    def route(self, x, y, clear):
        """Way back from (x, y): from each point jump to the crumb nearest the start that has a clear straight
        line (clear(p, q) -> bool), so loops and detours are cut. Stops DOCK_GAP m short of the start (the dock),
        where the Create3 Dock action takes over."""
        s = self.pts[0]
        pts = [p for p in self.pts[::-1] if math.hypot(p[0] - s[0], p[1] - s[1]) >= self.DOCK_GAP]
        out, cur, i = [], (x, y), 0
        while i < len(pts):
            near = [k for k in range(len(pts) - 1, i - 1, -1)
                    if math.hypot(pts[k][0] - cur[0], pts[k][1] - cur[1]) <= self.REACH]
            j = next((k for k in near if clear(cur, pts[k])), i)  # none clear: just take the next crumb
            out.append(pts[j])
            cur, i = pts[j], j + 1
        return out


def angle_diff(a, b):
    """a - b wrapped to -pi..pi."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi

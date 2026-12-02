"""Simple LiDAR + odometry grid map and 'go where it's open and not visited yet' exploration."""
import math
import cv2
import numpy as np

RES, SIZE = 0.1, 200  # 10 cm cells, 20 x 20 m around the first pose
VIEW, SCALE = 80, 3   # map window: 8 x 8 m around the robot, shown at 240 x 240 px


class Map:
    def __init__(self):
        self.hits = np.zeros((SIZE, SIZE), np.uint8)  # LiDAR returns (and bumps) per cell, capped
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
        i = ((y + r[ok] * np.sin(a[ok]) - self.origin[1]) / RES + SIZE / 2).astype(int)
        j = ((x + r[ok] * np.cos(a[ok]) - self.origin[0]) / RES + SIZE / 2).astype(int)
        inb = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE)
        i, j = i[inb], j[inb]
        self.hits[i, j] = np.minimum(self.hits[i, j].astype(int) + 1, 50)

    def mark_ahead(self, pose, d=0.25):
        """Bump / cliff: mark the spot in front of the robot as blocked."""
        x, y, th = pose
        c = self.cell(x + d * math.cos(th), y + d * math.sin(th))
        if c:
            self.hits[max(0, c[0] - 1):c[0] + 2, max(0, c[1] - 1):c[1] + 2] = 50

    def pick_heading(self, pose, open_dist):
        """Direction to explore (rad, robot frame, + = left): open on the LiDAR and least visited.
        open_dist(angle) -> free distance in that direction. None if every direction is blocked."""
        x, y, th = pose
        best = None
        for k in range(12):
            a = -math.pi + k * math.pi / 6
            free = min(open_dist(a), 2.0)
            if free < 0.6:
                continue
            cells = [self.cell(x + d * math.cos(th + a), y + d * math.sin(th + a)) for d in np.arange(0.4, free, RES)]
            seen = np.mean([self.visited[c] for c in cells if c] or [1.0])
            score = free - 1.5 * seen + (0.2 if abs(a) < 0.6 else 0.0)  # small bias to keep going forward
            if best is None or score > best[0]:
                best = (score, a)
        return best and best[1]

    def image(self, pose):
        """BGR picture of the 8 x 8 m around the robot: dark = unknown, blue = visited, white = obstacle."""
        x, y, th = pose
        i, j = self.cell(x, y) or (SIZE // 2, SIZE // 2)
        img = np.full((SIZE, SIZE, 3), 35, np.uint8)
        img[self.visited] = (110, 70, 30)
        img[self.hits >= 2] = (235, 235, 235)
        i0, j0 = min(max(i - VIEW // 2, 0), SIZE - VIEW), min(max(j - VIEW // 2, 0), SIZE - VIEW)
        big = cv2.resize(img[i0:i0 + VIEW, j0:j0 + VIEW][::-1], (VIEW * SCALE, VIEW * SCALE),
                         interpolation=cv2.INTER_NEAREST)
        px, py = (j - j0) * SCALE + 1, (VIEW - 1 - (i - i0)) * SCALE + 1  # rows flipped so +y is up
        cv2.circle(big, (px, py), 6, (0, 0, 255), -1)
        cv2.line(big, (px, py), (int(px + 14 * math.cos(th)), int(py - 14 * math.sin(th))), (0, 0, 255), 2)
        return big


def angle_diff(a, b):
    """a - b wrapped to -pi..pi."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi

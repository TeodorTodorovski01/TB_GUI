import math
import numpy as np
import explore

LIDAR_YAW = math.pi / 2  # same as server.py (checked with tf2_echo base_link rplidar_link)
N = 720
AMIN, INC = -math.pi, 2 * math.pi / N


def scan_with(robot_angle, dist):
    """One LiDAR return at robot_angle (robot frame) and nothing else."""
    r = np.full(N, np.inf)
    r[int(round((robot_angle - LIDAR_YAW - AMIN) / INC)) % N] = dist
    return r


def hit_cells(m):
    return {tuple(c) for c in np.argwhere(m.hits > 0)}


# return straight ahead lands 1 m in front of the robot, for two headings
m = explore.Map()
m.update((0.0, 0.0, 0.0), scan_with(0.0, 1.0), AMIN, INC, LIDAR_YAW)
assert hit_cells(m) == {(100, 110)}, hit_cells(m)  # row = y, col = x; 1 m = 10 cells in +x
m = explore.Map()
m.update((0.0, 0.0, math.pi / 2), scan_with(0.0, 1.0), AMIN, INC, LIDAR_YAW)
assert hit_cells(m) == {(110, 100)}, hit_cells(m)  # facing +y
assert m.visited[100, 100]

# already drove along +x: exploring should not pick straight ahead again
m = explore.Map()
for x in np.arange(0, 3, 0.1):
    m.update((x, 0.0, 0.0), np.full(N, np.inf), AMIN, INC, LIDAR_YAW)  # marks the driven path as visited
a = m.pick_heading((0.0, 0.0, 0.0), lambda a: 3.0)
assert a is not None and abs(a) > 0.1, a  # anything but straight down the visited path
# walls everywhere -> nothing to pick
assert m.pick_heading((0.0, 0.0, 0.0), lambda a: 0.3) is None
# only the left is open -> left
assert abs(m.pick_heading((0.0, 0.0, 0.0), lambda a: 2.0 if abs(a - math.pi / 2) < 0.1 else 0.3) - math.pi / 2) < 1e-6

m.mark_ahead((0.0, 0.0, 0.0))
assert m.bumps[100, 102] and not m.clear((0.0, 0.0), (0.5, 0.0))
assert m.image((0.0, 0.0, 0.3)).shape == (240, 240, 3)
assert abs(explore.angle_diff(0.1, 2 * math.pi - 0.1) - 0.2) < 1e-9
# breadcrumbs: one per 0.3 m
t = explore.Trail((0.0, 0.0))
for x in np.arange(0, 3.01, 0.05):
    t.add(x, 0.0)
for y in np.arange(0, 3.01, 0.05):
    t.add(3.0, y)
assert 18 <= len(t.pts) <= 22, len(t.pts)
# L-shaped trail, open room: go straight to the last crumb before the dock (one diagonal leg)
r = t.route(3.0, 3.0, explore.Map().clear)
assert len(r) == 1 and math.hypot(*r[0]) >= explore.Trail.DOCK_GAP, r
# wall across the diagonal: must go back via the corner
m = explore.Map(); m.cell(0, 0)
for k in np.arange(0.5, 2.6, 0.05):
    c = m.cell(k, 3.0 - k); m.hits[c] = 50
r = t.route(3.0, 3.0, m.clear)
assert any(abs(p[0] - 3.0) < 0.31 and p[1] < 0.6 for p in r), r  # passes near the corner (3, 0)
assert all(m.clear(a, b) for a, b in zip([(3.0, 3.0)] + r, r)), 'route crosses the wall'
# loop cut: out 0 -> 3 m, back to 1.2 m -> trail is the crumbs up to ~1.2 m, then grows again from there
t = explore.Trail((0.0, 0.0))
for x in list(np.arange(0, 3.01, 0.05)) + list(np.arange(3.0, 1.19, -0.05)):
    t.add(x, 0.0)
assert len(t.pts) <= 6 and max(p[0] for p in t.pts) < 1.5, t.pts
for y in np.arange(0, 1.01, 0.05):
    t.add(1.2, y)
assert all(math.hypot(a[0] - b[0], a[1] - b[1]) < 0.45 for a, b in zip(t.pts, t.pts[1:])), 'gap in trail'
# a wall between the old and new crumb: no cut
t = explore.Trail((0.0, 0.0))
for x in np.arange(0, 3.01, 0.05):
    t.add(x, 0.0, lambda p, q: False)
n = len(t.pts)
t.add(0.6, 0.2, lambda p, q: False)
assert len(t.pts) == n + 1
# unvisited open direction beats a longer visited one
m = explore.Map()
for x in np.arange(0, 3, 0.1):
    m.update((x, 0.0, 0.0), np.full(N, np.inf), AMIN, INC, LIDAR_YAW)
a = m.pick_heading((0.0, 0.0, 0.0), lambda a: 3.0 if abs(a) < 0.1 else 1.0)
assert abs(a) > 0.1, a
# person stands 1 m ahead for 5 s, then walks off: gone from the map within ~3 s; the wall behind stays
def scan_ahead(d):
    r = np.full(N, 2.5)  # round room, wall 2.5 m away all around
    r[[int(round((b - LIDAR_YAW - AMIN) / INC)) % N for b in np.linspace(-0.05, 0.05, 5)]] = d
    return r
m = explore.Map()
for _ in range(40):
    m.update((0.0, 0.0, 0.0), scan_ahead(1.0), AMIN, INC, LIDAR_YAW)
assert m.walls()[100, 110] and not m.clear((0.0, 0.0), (2.0, 0.0))
for _ in range(24):
    m.update((0.0, 0.0, 0.0), scan_ahead(2.5), AMIN, INC, LIDAR_YAW)
assert not m.walls()[100, 110] and m.clear((0.0, 0.0), (1.8, 0.0)), 'person still on the map'
assert m.walls()[100, 125] and m.walls()[125, 100] and m.walls()[100, 75], 'wall faded'
# bump marks survive the LiDAR seeing through them (low / invisible obstacles, cliffs)
m.mark_ahead((0.0, 0.0, 0.0))
for _ in range(50):
    m.update((0.0, 0.0, 0.0), scan_ahead(2.5), AMIN, INC, LIDAR_YAW)
assert m.bumps[100, 102]
print('ok')

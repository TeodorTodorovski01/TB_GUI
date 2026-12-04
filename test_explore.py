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

# --- coverage search. Room 0..4 x -2..2 m split by a wall at x = 2 with a door at y 1..2; left half checked
def room():
    m = explore.Map()
    m.cell(0.0, 0.0)
    for xx in np.arange(-0.05, 4.06, 0.1):
        for yy in np.arange(-2.05, 2.06, 0.1):
            c = m.cell(xx, yy)
            edge = xx < 0 or xx > 4 or abs(yy) > 2 or (abs(xx - 2) < 0.06 and yy < 1.0)
            m.hits[c], m.free[c] = (15, False) if edge else (0, True)
    return m
m = room()
m.seen[:, :m.cell(1.9, 0)[1]] = True
path, gain, goal = m.plan((0.5, -1.0, 0.0))
assert path and gain > 1.0 and path[-1] == goal, (path, gain)
assert goal[0] > 1.4 and goal[1] > 0.5, goal  # at (or through) the door: looks into the unchecked side
pts = [(0.5, -1.0)] + path
assert all(m.clear(a, b, 1) for a, b in zip(pts, pts[1:])), 'path cuts through the wall'
# look around from 3 spots on the right: everything reachable is checked -> plan says done
for a in np.arange(0, 2 * math.pi, 0.2):
    for spot in ((3.0, 0.0), (3.0, -1.5), (3.0, 1.5)):
        m.see((*spot, a), math.radians(42), rng=3.0)
assert m.plan((0.5, -1.0, 0.0))[0] is None, 'should be done'
# re-routing to a known goal, banned goals, local steering around a box
m = room()
m.seen[:, :m.cell(1.9, 0)[1]] = True
r = m.route_to((0.5, -1.0, 0.0), (3.0, -1.0))
assert r and r[-1][0] > 2.9 and any(p[1] > 0.9 for p in r), r  # through the door
assert m.route_to((0.5, -1.0, 0.0), (9.0, 0.0)) is None  # off the known floor
g1 = m.plan((0.5, -1.0, 0.0))[2]
g2 = m.plan((0.5, -1.0, 0.0), banned=[g1])[2]
assert g2 and math.dist(g1, g2) >= 0.5, (g1, g2)
fwd, left = np.array([0.8, 0.8, 0.8]), np.array([-0.1, 0.0, 0.1])  # box 0.8 m straight ahead
assert explore.free_ahead(fwd, left, 0.0, 0.21) < 0.7 and explore.free_ahead(fwd, left, 0.6, 0.21) == math.inf
b = explore.steer(fwd, left, 0.0, 0.7, 0.21)
assert b is not None and 0.1 < abs(b) < 0.6, b  # swerves a bit, not a big detour
assert explore.steer(np.array([0.3] * 41), np.linspace(-2, 2, 41), 0.0, 0.35, 0.21, max_off=0.5) is None  # wall
# the wall stops the camera: looking left from the right half, the far side of the wall stays unchecked
m = room()
m.see((3.0, -1.0, math.pi), math.radians(42), rng=3.0)
assert m.seen[m.cell(2.5, -1.0)] and not m.seen[m.cell(1.5, -1.0)]

m = explore.Map()
m.update((0.0, 0.0, 0.0), np.full(N, np.inf), AMIN, INC, LIDAR_YAW)
m.mark_ahead((0.0, 0.0, 0.0))
assert m.bumps[100, 102] and not m.clear((0.0, 0.0), (0.5, 0.0))
assert m.image((0.0, 0.0, 0.3)).shape == (explore.VIEW * explore.SCALE,) * 2 + (3,)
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
# person stands 1 m ahead for 5 s (long enough to count as fixed), then walks off: gone after ~5 s of clear looks;
# the wall behind stays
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
assert m.walls()[100, 110], 'stood still 5 s: kept a while longer'
for _ in range(20):
    m.update((0.0, 0.0, 0.0), scan_ahead(2.5), AMIN, INC, LIDAR_YAW)
assert not m.walls()[100, 110] and m.clear((0.0, 0.0), (1.8, 0.0)), 'person still on the map'
assert m.walls()[100, 125] and m.walls()[125, 100] and m.walls()[100, 75], 'wall faded'
# bump marks survive the LiDAR seeing through them (low / invisible obstacles, cliffs)
m.mark_ahead((0.0, 0.0, 0.0))
for _ in range(50):
    m.update((0.0, 0.0, 0.0), scan_ahead(2.5), AMIN, INC, LIDAR_YAW)
assert m.bumps[100, 102]
# --- drive page: narrow gaps from a simulated scan (robot frame; poles = 3 cm radius, wall 2 m ahead)
LX = -0.04
def sim_scan(poles, wall_x=2.0, slant=None):
    r = np.full(N, np.inf)
    for k in range(N):
        a = AMIN + k * INC + LIDAR_YAW  # beam angle in the robot frame
        d, u = np.array([math.cos(a), math.sin(a)]), []
        if d[0] > 1e-6:
            u.append((wall_x - LX) / d[0] if slant is None else math.inf)
        if slant is not None and d[1] > 1e-6:  # wall along the robot's left side, y = slant (seen at a grazing angle)
            u.append(slant / d[1])
        for px, py in poles:  # ray / circle
            o = np.array([LX - px, -py]); b = o @ d; c = o @ o - 0.03 ** 2
            if b * b - c >= 0 and -b - math.sqrt(b * b - c) > 0:
                u.append(-b - math.sqrt(b * b - c))
        r[k] = min(u) if u else np.inf
    return r
W = 0.342 + 0.05
g = explore.narrow_gaps(sim_scan([(1.0, 0.2), (1.0, -0.15)]), AMIN, INC, LIDAR_YAW, LX, W)
assert len(g) == 1 and 0.25 < math.dist(*g[0]) < 0.35 and all(0.9 < p[0] < 1.1 for p in g[0]), g
assert explore.narrow_gaps(sim_scan([(1.0, 0.3), (1.0, -0.3)]), AMIN, INC, LIDAR_YAW, LX, W) == [], 'wide gap flagged'
assert explore.narrow_gaps(sim_scan([], slant=0.5), AMIN, INC, LIDAR_YAW, LX, W) == [], 'grazing wall flagged'
assert explore.narrow_gaps(sim_scan([]), AMIN, INC, LIDAR_YAW, LX, W) == [], 'plain wall flagged'
fw, lf = explore.scan_points(sim_scan([(1.0, 0.2)]), AMIN, INC, LIDAR_YAW, LX)
assert any(abs(a - 0.97) < 0.05 and abs(b - 0.2) < 0.05 for a, b in zip(fw, lf))
# heading-up map: robot facing +y, an obstacle 1 m along +y is drawn straight above the centre; red line drawn
m = explore.Map()
m.cell(0.0, 0.0)
m.static[m.cell(0.0, 1.0)] = True  # a fixed obstacle: white
img = m.image_up((0.0, 0.0, math.pi / 2), gaps=[((-1.0, 0.2), (-1.0, -0.15))])  # gap behind: keeps the checked pixel clear
assert tuple(img[250 - 87, 250]) == (235, 235, 235), img[250 - 87, 250]  # cell centre 1.05 m (1 m ring is at 83 px)
assert tuple(img[250, 250 - 87]) != (235, 235, 235)  # not off to the side
assert (img[..., 2] > 200).sum() > 50  # red gap line
img = m.image_up((0.0, 0.0, math.pi / 2), span=3.0)  # zoomed in: same wall, twice as far from the centre in pixels
assert tuple(img[250 - 175, 250]) == (235, 235, 235), img[250 - 175, 250]
img = m.image_up((0.0, 0.0, math.pi / 2), span=3.0, back=0.2)  # robot near the bottom (row 400): wall 175 px above it
assert tuple(img[400 - 175, 250]) == (235, 235, 235), img[400 - 175, 250]
print('ok')

# person vs chair: a person walking by fades, a chair that stays becomes permanent and is remembered out of sight
def scan_with(obj):
    """Ranges from (0, 0, yaw 0) with an obstacle at obj (x, y) (or none); everything else open."""
    r = np.full(N, np.inf)
    if obj:
        a = math.atan2(obj[1], obj[0]) - LIDAR_YAW
        i = int(round((a - AMIN) / INC)) % N
        r[i - 2:i + 3] = math.hypot(*obj)
    return r
m = explore.Map()
pose = (0.0, 0.0, 0.0)
for k in range(10):  # person walks across 1.5 m ahead, ~1 scan per cell
    m.update(pose, scan_with((1.5, -0.5 + 0.1 * k)), AMIN, INC, LIDAR_YAW)
for _ in range(30):
    m.update(pose, scan_with(None), AMIN, INC, LIDAR_YAW)
assert not m.walls().any() and not m.static.any(), 'person walking by should be gone'
for _ in range(40):  # chair 1.2 m ahead, there all along
    m.update(pose, scan_with((1.2, 0.3)), AMIN, INC, LIDAR_YAW)
c = m.cell(1.2, 0.3)
near = lambda g: g[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2].any()  # the chair sits on a cell border
assert near(m.static), 'chair should be permanent'
m.update((0.0, -6.0, 0.0), np.full(N, np.inf), AMIN, INC, LIDAR_YAW)  # drove away: out of range
for _ in range(100):
    m.update((0.0, -6.0, 0.0), np.full(N, np.inf), AMIN, INC, LIDAR_YAW)
assert near(m.walls()), 'chair out of range must stay on the map'
for _ in range(10):  # back, chair moved away: a few clear looks are not enough...
    m.update(pose, scan_with(None), AMIN, INC, LIDAR_YAW)
assert near(m.walls())
for _ in range(40):  # ...5 s of clear looks are
    m.update(pose, scan_with(None), AMIN, INC, LIDAR_YAW)
assert not near(m.walls()), 'moved chair should go after ~5 s of clear looks'
# goal kept, route only changes when blocked
m = room()
r = m.route_to((0.5, -1.0, 0.0), (3.0, -1.0))
assert m.path_clear((0.5, -1.0, 0.0), r)
m.static[m.cell(*r[0])] = True  # something appears on the route
assert not m.path_clear((0.5, -1.0, 0.0), r)
print('static map ok')

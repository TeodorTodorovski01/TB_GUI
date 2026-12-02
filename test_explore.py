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
assert m.hits[100, 102] == 50
assert m.image((0.0, 0.0, 0.3)).shape == (240, 240, 3)
assert abs(explore.angle_diff(0.1, 2 * math.pi - 0.1) - 0.2) < 1e-9
print('ok')

"""More runs checks (tester): broken run files, map re-anchoring with turn + shift on a real scan-built map.
Needs ROS: .ci/test.sh (or the Pi)."""
import math, os, tempfile, threading
import numpy as np
import rclpy
import runs, explore, server

runs.USB, runs.RAM = '/nonexistent', tempfile.mkdtemp()
rclpy.init()
bot = server.bot = server.Bot()
settle = lambda: [t.join() for t in threading.enumerate() if t.name == 'run-save']
bot.det_mode, bot.nnt, bot.names = 'nn', {'cls': [53], 'hist': [], 'cfg': {}}, {'nn': 'apple'}
bot.pose, bot.docked, bot.dock_pose = (0.0, 0.0, 0.0), False, (0.0, 0.0, 0.0)
latest = lambda: os.path.basename(runs.latest(runs.RAM))

# broken / missing run files: Search must still work (new run, the broken one closed)
bot.start_search(); settle(); bot.searching = False
open(os.path.join(bot.run, 'state.npz'), 'wb').write(b'not a zip')
bot.check_runs()  # must not raise
bot.run = None; bot.start_search(); settle()
assert latest() == 'run_002' and bot.searching and not runs.is_open(os.path.join(runs.RAM, 'run_001'))
bot.searching = False
os.remove(os.path.join(bot.run, 'state.npz'))
bot.run = None; bot.start_search(); settle()
assert latest() == 'run_003' and not runs.is_open(os.path.join(runs.RAM, 'run_002'))
bot.searching = False
open(os.path.join(bot.run, 'meta.json'), 'w').write('{broken')
bot.run = None; bot.start_search(); settle()
assert latest() == 'run_004' and not runs.is_open(os.path.join(runs.RAM, 'run_003'))
os.makedirs(os.path.join(runs.RAM, 'run_x'))  # stray folder is ignored
assert runs.latest(runs.RAM).endswith('run_004')
print('broken run files ok')


# re-anchoring: same 6 x 6 m room mapped in odom frame A, then the robot docked, the odom frame changed to B
# (Create3 restarted: turn + shift) and the run carries on -> the moved map must match a map made in frame B
def room_map(off, poses):
    dx, dy, dt = off
    m = explore.Map()
    a = -math.pi + 2 * math.pi / 360 * np.arange(360)
    for wx, wy, wth in poses:  # world pose -> scan of the room walls at x, y = +-3
        b = a + server.LIDAR_YAW + wth
        c, s = np.cos(b), np.sin(b)
        with np.errstate(divide='ignore'):
            r = np.minimum(np.where(c > 0, (3 - wx) / c, np.where(c < 0, (-3 - wx) / c, np.inf)),
                           np.where(s > 0, (3 - wy) / s, np.where(s < 0, (-3 - wy) / s, np.inf)))
        pose = (dx + math.cos(dt) * wx - math.sin(dt) * wy, dy + math.sin(dt) * wx + math.cos(dt) * wy, wth + dt)
        for _ in range(35):  # long enough to become static
            m.update(pose, r, -math.pi, 2 * math.pi / 360, server.LIDAR_YAW)
    return m


A, B = (0.0, 0.0, 0.0), (0.7, -0.4, math.radians(35))
to = lambda off, p: (off[0] + math.cos(off[2]) * p[0] - math.sin(off[2]) * p[1], off[1] + math.sin(off[2]) * p[0] + math.cos(off[2]) * p[1], p[2] + off[2])
poses = [(0.3, 0.0, 0.0), (1.5, 1.0, 1.0), (-1.2, -1.0, 2.5)]
bot.dock_pose, bot.searching, bot.run = to(A, (0.0, 0.0, 0.0)), False, None
bot.start_search(new=True); settle()
bot.map, bot.spots, bot.trail = room_map(A, poses), [to(A, (1.5, 1.0, 0))[:2]], explore.Trail((0.3, 0.0))
bot.run_kind = 'battery'; bot.save_run(); settle()
bot.searching, bot.run, bot.dock_pose, bot.pose = False, None, to(B, (0.0, 0.0, 0.0)), to(B, (0.3, 0.0, 0.0))
bot.start_search(); settle()
assert bot.status.startswith('carrying on'), bot.status
assert np.allclose(bot.spots, [to(B, (1.5, 1.0, 0))[:2]]), bot.spots
ref = room_map(B, poses)
xy = lambda m: np.array([m.xy(c) for c in np.argwhere(m.static)])  # odom (x, y) of the wall cells (maps differ in origin)
got, want = xy(bot.map), xy(ref)
d = lambda a, b: np.mean([np.hypot(*(b - p).T).min() <= 0.15 for p in a])  # share of a within 1.5 cells of b
print(f'moved walls: {len(got)} cells, {d(got, want):.0%} on the frame-B walls; frame-B walls covered {d(want, got):.0%}')
assert d(got, want) > 0.97 and d(want, got) > 0.9
print('re-anchor ok')
import sys; sys.stdout.flush()
# /dev/shm/tb_runs wiped (logind RemoveIPC at logout) while root() is cached: re-created at once, no listdir error
import shutil
b0, _ = runs.root()
shutil.rmtree(b0)
b1, _ = runs.root()
assert os.path.isdir(b1) and runs.latest(b1) is None
print('wiped runs folder ok'); sys.stdout.flush()
os._exit(0)  # skip rclpy teardown

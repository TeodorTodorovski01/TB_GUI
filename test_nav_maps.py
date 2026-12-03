"""Growing map (recenter), saved floor map, Nav2 hand-off. Pure Python + numpy: no ROS needed for the map parts."""
import math, types
import numpy as np
import explore, server

N, AMIN, INC = 360, -math.pi, 2 * math.pi / 360

# 5. growing map: drive 15 m down a corridor (walls at y = +-1); the grid follows, things ahead land in the right cells
m = explore.Map()
_s = np.abs(np.sin(AMIN + INC * np.arange(N)))
ys = lambda x: np.where(_s > 1e-3, 1.0 / np.maximum(_s, 1e-3), np.inf)
for x in np.arange(0.0, 15.01, 0.1):
    m.update((x, 0.0, 0.0), ys(x), AMIN, INC, 0.0)
assert m.off[1] > 0 and m.off[0] == 0, m.off
assert m.cell(15.0, 0.0) and not m.on_edge((15.0, 0.0, 0.0))
assert m.walls()[m.cell(14.0, 1.0)] and m.walls()[m.cell(14.0, -1.0)] and not m.walls()[m.cell(14.0, 0.0)]
assert m.off == (0, 80) and m.cell(-2.5, 0.0) is None  # moved once (at 8 m); > 10 m behind the middle: dropped
assert m._reach((15.0, 0.0, 0.0))[0] is not None and m.route_known((15.0, 0.0, 0.0), (12.0, 0.0))
print(f'growing map: 15 m corridor, grid moved {m.off} cells, walls ahead in place ok')

# shift(): a cell keeps its odom position
a = np.zeros((explore.SIZE, explore.SIZE), np.uint8)
a[100, 150] = 7
b = explore.shift(a, 3, 40)
assert b[97, 110] == 7 and b.sum() == 7 and explore.shift(a, 0, 500).sum() == 0
print('shift ok')

# kept checked floor (homing) follows the grid when it moves
bot = types.SimpleNamespace(map=explore.Map())
bot.map.cell(0.0, 0.0)
bot.map.seen[bot.map.cell(3.0, 0.0)] = True
bot.kept = (bot.map.seen.copy(), [], bot.map.off)
bot.map.recenter(8.0, 0.0)
bot.kept_seen = types.MethodType(server.Bot.kept_seen, bot)
s = bot.kept_seen()
assert s[bot.map.cell(3.0, 0.0)] and s.sum() == 1
print('kept checked floor follows the grid ok')

# 6. saved floor map: made with the dock at (0, 0, 0), grid at origin (0, 0); now the dock is at (1, 0.5, +90 deg)
# (base restarted: new odom frame) and the live grid sits elsewhere -> the wall at (2, 0) lands at (1, 2.5)
import os, tempfile, runs
old = explore.Map()
old.cell(0.0, 0.0)
old.static[old.cell(2.0, 0.0)] = old.free[old.cell(1.0, 0.0)] = old.visited[old.cell(0.5, 0.0)] = True
base = tempfile.mkdtemp()
runs.save_floor(base, old.origin, (0.0, 0.0, 0.0), {k: getattr(old, k) for k in explore.FLOOR})
f = types.SimpleNamespace(dock_pose=None, docked=True, pose=(1.0, 0.5, math.pi / 2), floor_done=False, map=explore.Map(),
                          get_logger=lambda: types.SimpleNamespace(info=print, warn=print))
f.map.cell(0.37, -0.21)
f.load_floor = types.MethodType(server.Bot.load_floor, f)
f.load_floor(base)
near = lambda a, x, y: a[max(0, m_[0] - 1):m_[0] + 2, max(0, m_[1] - 1):m_[1] + 2].any() if (m_ := f.map.cell(x, y)) else False
assert f.floor_done and near(f.map.static, 1.0, 2.5) and near(f.map.free, 1.0, 1.5) and near(f.map.visited, 1.0, 1.0)
assert f.map.static.sum() == 1 and not near(f.map.static, 2.0, 0.0)
print('floor map: lined up by the dock (new odom frame, other grid origin) ok')
f2 = types.SimpleNamespace(dock_pose=None, docked=False, pose=(0.0, 0.0, 0.0), floor_done=False, map=explore.Map())
f2.load_floor = types.MethodType(server.Bot.load_floor, f2)
f2.load_floor(base)
assert not f2.floor_done and not f2.map.static.any()  # no dock pose, not on the dock: skipped, tries next run
f2.docked, f2.get_logger = True, f.get_logger
f2.load_floor(tempfile.mkdtemp())
assert f2.floor_done  # no saved map yet: fine, nothing to load
print('floor map: skipped without a dock / without a file ok')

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

# 4. Nav2 hand-off with a fake action client: goal in SLAM's map frame, arrive, fail -> drive itself, our command cancels
NS = types.SimpleNamespace
mk = lambda: NS(header=NS(frame_id='', stamp=None), pose=NS(position=NS(x=0.0, y=0.0), orientation=NS(z=0.0, w=1.0)))
server.NavigateToPose = NS(Goal=lambda: NS(pose=mk()))
class Fut:
    def __init__(s, v=None): s.v, s.cb = v, []
    def add_done_callback(s, cb): s.cb.append(cb)
    def result(s): return s.v
    def fire(s, v): s.v = v; [cb(s) for cb in s.cb]
sent = []
class Client:
    def server_is_ready(s): return True
    def send_goal_async(s, g): f = Fut(); sent.append((g, f)); return f
class Handle:
    def __init__(s, ok=True): s.accepted, s.res, s.cancelled = ok, Fut(), False
    def get_result_async(s): return s.res
    def cancel_goal_async(s): s.cancelled = True
n = NS(nav2=Client(), slam_on=True, slam_c0=(1.0, 0.0, math.pi / 2), pose=(0.0, 0.0, 0.0), moving=True, rev_from=None,
       get_clock=lambda: NS(now=lambda: NS(to_msg=lambda: None)), get_logger=lambda: NS(warn=lambda m: None),
       nav2_goal=None, nav2_state=None, nav2_h=None, nav2_k=0, nav2_off=0.0, nav2_prog=(0.0, (0.0, 0.0)), pub=NS(publish=lambda m: None), status='')
for k in ('nav2_go', '_nav2_sent', '_nav2_done', 'nav2_cancel', 'drive'):
    setattr(n, k, types.MethodType(getattr(server.Bot, k), n))
assert n.nav2_go(2.0, 0.0, 0.0) == 'moving' and len(sent) == 1 and not n.moving
p = sent[0][0].pose.pose
assert sent[0][0].pose.header.frame_id == 'map' and abs(p.position.x - 1.0) < 1e-9 and abs(p.position.y - 2.0) < 1e-9
assert n.nav2_go(2.1, 0.0, 0.1) == 'moving' and len(sent) == 1  # same goal (within 0.3 m): not re-sent
h = Handle(); sent[0][1].fire(h)
h.res.fire(NS(status=server.GoalStatus.STATUS_SUCCEEDED))
assert n.nav2_go(2.0, 0.0, 0.2) == 'arrived'
print('Nav2: goal in the map frame, arrived ok')
# goal replaced before Nav2 accepted the old one: the old one is cancelled when it comes, the new one stays
n.nav2_go(5.0, 5.0, 1.0); n.nav2_go(-5.0, 0.0, 1.1)
old, new = Handle(), Handle()
sent[-2][1].fire(old); sent[-1][1].fire(new)
assert old.cancelled and not new.cancelled and n.nav2_h is new and n.nav2_state == 'moving'
# our own command (bump back-off, STOP, look-around) takes the wheel back
n.drive(-0.05, 0.0)
assert new.cancelled and n.nav2_goal is None
print('Nav2: stale goal cancelled, own command cancels ok')
# Nav2 fails a goal: drives itself for NAV2_OFF s, then tries Nav2 again
n.nav2_go(3.0, 0.0, 2.0); h = Handle(); sent[-1][1].fire(h); h.res.fire(NS(status=server.GoalStatus.STATUS_ABORTED))
assert n.nav2_go(3.0, 0.0, 2.1) is None and n.nav2_go(3.0, 0.0, 2.0 + server.NAV2_OFF - 1) is None
assert n.nav2_go(3.0, 0.0, 2.0 + server.NAV2_OFF + 1) == 'moving'
Handle(ok=False) and sent[-1][1].fire(Handle(ok=False))  # refused
assert n.nav2_go(3.0, 0.0, 40.0) is None
n.slam_on, n.nav2_off = False, 0.0
assert n.nav2_go(3.0, 0.0, 99.0) is None  # no SLAM from the PC: drives itself
# accepted but the robot doesn't move (Nav2 stuck in recoveries): after NAV2_STALL s it drives itself
n.slam_on, n.nav2_state, n.nav2_goal = True, None, None
assert n.nav2_go(4.0, 0.0, 200.0) == 'moving' and n.nav2_go(4.0, 0.0, 200.0 + server.NAV2_STALL - 1) == 'moving'
assert n.nav2_go(4.0, 0.0, 200.0 + server.NAV2_STALL + 1) is None
print('Nav2: failed / refused / no SLAM / stalled -> drives itself ok')

# 4. detections: the PC's net first, then the camera chip, then the Pi's CPU
import json
clk = [100.0]
server.time = types.SimpleNamespace(monotonic=lambda: clk[0], time=__import__('time').time, sleep=lambda s: None)
d = NS(pcnn=(99.5, 'pc-msg'), camnn=(99.8, 'cam-msg'))
d.ext_dets = types.MethodType(server.Bot.ext_dets, d)
assert d.ext_dets() == ('pc', 'pc-msg')
d.pcnn = (98.0, 'pc-msg')  # PC stale (> 1 s)
assert d.ext_dets() == ('camera', 'cam-msg')
d.camnn = (0.0, None)
assert d.ext_dets() == ('cpu', None)
print('detections: PC > camera chip > CPU ok')

# 7. state for the PC's recorder
out = []
r = NS(homing=False, searching=True, returning=False, following=False, status='searching: driving', run='/x/run_004',
       run_info={'name': 'run_004'}, state_pub=NS(publish=out.append))
r.pub_state = types.MethodType(server.Bot.pub_state, r)
r.pub_state()
r.searching, r.run = False, None
r.pub_state()
a, b = json.loads(out[0].data), json.loads(out[1].data)
assert a == {'active': True, 'what': 'searching', 'status': 'searching: driving', 'run': 'run_004'} and not b['active'], (a, b)
print('state for the recorder ok')

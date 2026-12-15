"""Regressions from the tester pass before the v1.1.0 merge (2026-12-03)."""
import math, types
import numpy as np
import server, explore

clock = [0.0]
server.time = types.SimpleNamespace(monotonic=lambda: clock[0])
log = lambda: types.SimpleNamespace(info=lambda m: None, warn=lambda m: None, error=lambda m: None)

# 1. battery low while a return homes on the beacon: no return <-> homing flip every tick, and the run stays open
ends = []
b = types.SimpleNamespace(
    pose=(0.0, 0.0, 0.0), map=explore.Map(), battery=10, seek=False, homing=False, kept=None, nav2_go=lambda *a: None, nav2_goal=None, searching=False, returning=True,
    frame=np.zeros((250, 250, 3), np.uint8), scan=object(), search_t=0.0, seen=1e12, mode='home', status='',
    trail=explore.Trail((-1.0, 0.0)), crumbs=[],  # last crumb reached: the beam leads
    spots=[], path=[], goal=None, bans={}, beacon={},
    dock_vis=False, run_kind='battery', end_run=lambda *a, **k: ends.append(a), save_run=lambda *a: None,
    get_logger=log, cmd=(0.0, 0.0))
b.drive = lambda x, z: setattr(b, 'cmd', (x, z))
b.heard = lambda *a, **k: True                       # beacon heard all the time
b.seek_step = lambda now: setattr(b, 'status', 'homing')  # stands in for the beam homing
for n in ('seek_home', '_search_step', 'link_lost', 'start_return', 'return_step', 'stop_search'):
    setattr(b, n, types.MethodType(getattr(server.Bot, n), b))
b.return_step()
assert b.homing and b.seek and b.searching and not b.returning
states = []
for _ in range(20):
    clock[0] += 0.1
    b._search_step()
    states.append((b.returning, b.searching))
assert all(s == (False, True) for s in states), states  # stays homing
assert not ends, 'a battery return must not close the run (it carries on at 80 %)'
print('battery low + homing: no flip, run kept ok')

# 1b. beacon heard while crumbs are left: ignored, it keeps driving the crumbs
g = types.SimpleNamespace(**{k: v for k, v in vars(b).items() if k not in ('seek_home', '_search_step', 'link_lost', 'start_return', 'return_step', 'stop_search')})
g.returning, g.searching, g.seek, g.homing, g.crumbs, g.ck, g.cbans, g.kroute, g.kplan_t, g.pick_t = True, False, False, False, [(2.0, 0.0)], 0, {}, None, 1e9, 1e9
g.prog, g.blocked, g.route, g.dock_vis = (clock[0], (0.0, 0.0)), None, [], False
g.go_to = lambda *a: 'moving'
g.return_step = types.MethodType(server.Bot.return_step, g)
g.return_step()
assert g.returning and not g.homing and not g.seek, (g.returning, g.homing, g.status)
print('beacon before the last crumb: ignored ok')

# 2. breadcrumbs in the SLAM-corrected frame (same as the map and the pose)
c = types.SimpleNamespace(slam_r=(1.0, 0.5, 0.3), dock_wait=False, docked=False, trail=explore.Trail((0.0, 0.0)),
                          map=explore.Map(), pose=None, pose_t=0.0,
                          odom_pub=types.SimpleNamespace(publish=lambda m: None))
c.on_odom = types.MethodType(server.Bot.on_odom, c)
msg = lambda x, y: types.SimpleNamespace(pose=types.SimpleNamespace(pose=types.SimpleNamespace(
    position=types.SimpleNamespace(x=x, y=y), orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0))))
for x in np.linspace(0, 2, 30):
    c.on_odom(msg(x, 0.0))
assert math.dist(c.trail.pts[-1], c.pose[:2]) < 0.35, (c.trail.pts[-1], c.pose)
print('crumbs follow the SLAM-corrected pose ok')

# 3. follow person with nobody ever in view stops by itself (no page needed)
f = types.SimpleNamespace(battery=None, frame=np.zeros((250, 250, 3), np.uint8), scan=object(), pose=(0.0, 0.0, 0.0),
                          mode='follow', nnb=(0.0, [], []), seen=-1e9, get_logger=log, status='', cmd=(0.0, 0.0))
f.drive = lambda x, z: setattr(f, 'cmd', (x, z))
f.stop_search = lambda m: (setattr(f, 'following', False), setattr(f, 'status', m))
for n in ('start_follow', 'follow_step', 'link_lost'):
    setattr(f, n, types.MethodType(getattr(server.Bot, n), f))
f.start_follow()
for _ in range(350):
    clock[0] += 0.1
    f.follow_step()
    if not f.following:
        break
assert not f.following and 'no person' in f.status, f.status
f.battery = 10
f.start_return = lambda m: False
f.start_follow(); clock[0] += 0.1; f.follow_step()
assert not f.following and 'battery' in f.status, f.status
print('follow stops: nobody seen 30 s / battery low ok')

# 4. robot on the grid's edge row: planners give None instead of an IndexError (which ended the server)
m = explore.Map()
m.update((0.0, 0.0, 0.0), np.full(720, 2.0), -math.pi, 2 * math.pi / 720, math.pi / 2)  # sets the grid origin
edge = m.xy((explore.SIZE - 1, 100))
for fn in (lambda: m.route_known((edge[0], edge[1], 0.0), (0.0, 0.0)), lambda: m.route_to((edge[0], edge[1], 0.0), (0.0, 0.0)),
           lambda: m.route_near((edge[0], edge[1], 0.0), (0.0, 0.0)), lambda: m.plan((edge[0], edge[1], 0.0))[0]):
    assert fn() is None
print('grid edge: no crash ok')

# 5. route_known cost: A* on an open 8 x 8 m map
import time as _t
m = explore.Map()
N, AMIN, INC = 720, -math.pi, 2 * math.pi / 720
for x in np.linspace(-3.5, 3.5, 15):
    for y in np.linspace(-3.5, 3.5, 15):
        m.update((x, y, 0.0), np.full(N, np.inf), AMIN, INC, math.pi / 2)  # no returns: open floor
t0 = _t.perf_counter()
r = m.route_known((-3.0, -3.0, 0.0), (3.0, 3.0))
dt = _t.perf_counter() - t0
print(f'route_known across an open 8 m map: {dt * 1000:.0f} ms (PC), {len(r)} waypoints')
assert r, r  # time printed only: a busy CI box must not fail it (Pi budget ~150 ms)

"""Tester pass 2 (exp/tester2): the carry-on after charging step by step (wake at the notice, /dock_status lagging or
leading the undock result, STOP in between), STOP while charging, the sensor grace after waking, and the web side
(late job never runs + Connection: close, bad input 400, concurrent Search clicks). Needs ROS: .ci/test.sh"""
import json, os, tempfile, threading, time, types, http.client
from http.server import ThreadingHTTPServer
import rclpy
import runs, explore, server

runs.USB, runs.RAM = '/nonexistent', tempfile.mkdtemp()
rclpy.init()
bot = server.bot = server.Bot()
bot.odom_pub = types.SimpleNamespace(publish=lambda m: None)  # fake odometry below is not an Odometry message
settle = lambda: [t.join() for t in threading.enumerate() if t.name == 'run-save']
dock = lambda d: bot.on_dock(types.SimpleNamespace(is_docked=d, dock_visible=False))
calls = []
bot.undock_then = calls.append  # fn = what runs when the undock action succeeded
bot.undock_c = types.SimpleNamespace(server_is_ready=lambda: True)


def charged_run():
    """A run that went home for a charge; robot docked, in standby, 85 %, page open. Returns the run."""
    runs.RAM = tempfile.mkdtemp()
    bot.det_mode, bot.nnt, bot.names = 'nn', {'cls': [53], 'hist': [], 'cfg': {}}, {'nn': 'apple'}
    bot.pose, bot.pose_t, bot.docked, bot.dock_pose = (0.3, 0.0, 0.0), time.monotonic(), False, (0.0, 0.0, 0.0)
    bot.run, bot.searching, bot.returning, bot.pending_start, bot.dock_wait, bot.auto_off = None, False, False, None, False, None
    bot.map, bot.spots, bot.trail = explore.Map(), [], explore.Trail((0.0, 0.0))
    bot.start_search(new=True)
    run = bot.run
    bot.run_kind = 'battery'; bot.save_run(); settle()
    bot.searching = False
    dock(True)
    bot.set_power(False)
    bot.battery, bot.seen = 85, time.monotonic()
    bot.scan_runs()
    calls.clear()
    return run


# notice: wakes at its start, undocks after 10 s
run = charged_run()
assert bot.standby and bot.odom_sub is None
bot.check_runs()
assert bot.auto_t is not None and 'in 10 s' in bot.status and not bot.standby and bot.odom_sub is not None, bot.status
assert not calls
bot.auto_t = time.monotonic() - 0.1; bot.check_runs()
assert len(calls) == 1 and 'undocking' in bot.status

# /dock_status lags the result: search starts when it says undocked, dock pose = fresh odom there
calls[0]()
assert bot.pending_start and not bot.searching
bot.pose, bot.pose_t = (5.0, 5.0, 1.0), time.monotonic()
dock(False)
assert bot.searching and bot.status.startswith('carrying on') and bot.pending_start is None, bot.status
assert bot.dock_pose == (5.0, 5.0, 1.0) and bot.trail.pts == [(5.0, 5.0)]
print('carry-on, dock_status lagging ok')

# /dock_status leads the result: dock pose at the flip, search 5 s after the result (fallback)
run = charged_run()
bot.check_runs(); bot.auto_t = time.monotonic() - 0.1; bot.check_runs()
bot.pose, bot.pose_t = (5.0, 5.0, 1.0), time.monotonic()
dock(False)
assert not bot.searching and bot.dock_pose == (5.0, 5.0, 1.0)
calls[0]()
bot.check_runs()
assert not bot.searching and bot.pending_start
bot.pending_start -= 5.1; bot.check_runs()
assert bot.searching and bot.status.startswith('carrying on') and bot.run == run, bot.status
print('carry-on, dock_status leading ok')

# stale pose at the flip (odom was unsubscribed): dock pose = first fresh odom
run = charged_run()
bot.pose_t -= 5.0
dock(False)
assert bot.dock_wait and bot.dock_pose == (0.0, 0.0, 0.0)
bot.on_odom(types.SimpleNamespace(pose=types.SimpleNamespace(pose=types.SimpleNamespace(
    position=types.SimpleNamespace(x=1.0, y=2.0), orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0)))))
assert not bot.dock_wait and bot.dock_pose[:2] == (1.0, 2.0) and bot.trail.pts[0] == (1.0, 2.0)
print('dock pose from fresh odom ok')

# STOP between the undock result and /dock_status: no search, no 2nd undock
run = charged_run()
bot.check_runs(); bot.auto_t = time.monotonic() - 0.1; bot.check_runs()
calls[0](); bot.estop()
bot.pose_t = time.monotonic(); dock(False)
assert not bot.searching and bot.pending_start is None
dock(True); bot.seen = time.monotonic(); bot.scan_runs(); calls.clear(); bot.check_runs()
assert bot.auto_t is None and not calls and runs.is_open(run)
print('STOP after the undock result ok')

# STOP while charging, outside the notice: no automatic undock afterwards; Search still carries on
run = charged_run()
bot.battery = 50; bot.scan_runs(); bot.check_runs()
bot.estop()
bot.battery, bot.seen = 85, time.monotonic(); bot.scan_runs()
for _ in range(3):
    bot.check_runs()
assert bot.auto_t is None and not calls and runs.is_open(run), bot.status
bot.pose_t = time.monotonic(); dock(False)
bot.start_search()
assert bot.searching and bot.run == run and bot.status.startswith('carrying on') and bot.auto_off is None, bot.status
print('STOP while charging ok')

# sensor grace: waits up to 15 s after Search for camera / LiDAR / odometry, then stops
bot.estop(); runs.RAM = tempfile.mkdtemp(); bot.docked = False
bot.frame, bot.seen = None, time.monotonic()
bot.start_search(new=True); bot._search_step()
assert bot.searching and 'waiting' in bot.status, bot.status
bot.search_t -= 15.1; bot._search_step()
assert not bot.searching and 'no camera' in bot.status, bot.status
print('sensor grace ok')

# ---- web ----
bot.estop(); settle()
runs.RAM = tempfile.mkdtemp()
bot.docked, bot.pose, bot.searching, bot.run = False, (0.0, 0.0, 0.0), False, None
spin = threading.Thread(target=rclpy.spin, args=(bot,), daemon=True)
spin.start()
web = ThreadingHTTPServer(('127.0.0.1', 0), server.H)
threading.Thread(target=web.serve_forever, daemon=True).start()
bot.call(lambda: None)
conn = lambda: http.client.HTTPConnection('127.0.0.1', web.server_port, timeout=10)


def get(c, p):
    c.request('GET', p); r = c.getresponse(); return r, r.read().decode()


# ROS thread busy > 3 s: 503 + Connection: close, the job (a new run) never runs later
t = threading.Thread(target=lambda: bot.call(lambda: time.sleep(4.0), timeout=10)); t.start(); time.sleep(0.2)
r, b = get(conn(), '/api/search?new=1')
assert r.status == 503 and r.getheader('Connection') == 'close', (r.status, r.getheaders())
t.join(); bot.call(lambda: None); time.sleep(0.3)
assert os.listdir(runs.RAM) == [] and not bot.searching, os.listdir(runs.RAM)
print('busy: 503 + close, late job dropped ok')

# bad input: 400, the keep-alive connection still works after it
c = conn()
for p in ('/api/drive?x=abc', '/api/drive?z=xyz', '/api/target?do=load&mode=zz&name=a', '/api/frame?k=dmap&span=abc'):
    r, b = get(c, p)
    assert r.status == 400, (p, r.status, b)
r, b = get(c, '/api/info')
assert r.status == 200 and json.loads(b)['searching'] is False
print('bad input 400 ok')

# Search clicked 3x at once (double click + 2nd tab): one run
ts = [threading.Thread(target=lambda: get(conn(), '/api/search')) for _ in range(3)]
[t.start() for t in ts]; [t.join() for t in ts]; settle()
assert sorted(d for d in os.listdir(runs.RAM) if d.startswith('run_')) == ['run_001'] and bot.searching, os.listdir(runs.RAM)
get(conn(), '/api/stop'); settle()
print('concurrent Search ok')

# bumped on the way to a goal: same goal on a new route; banned (another one planned) only if it can't be reached now
import math
import numpy as np
bot.det_mode, bot.seek, bot.searching, bot.returning, bot.run = 'nn', False, True, False, None
bot.frame = np.zeros((250, 250, 3), np.uint8)
bot.scan = types.SimpleNamespace(ranges=[3.0] * 360, angle_min=-math.pi, angle_increment=2 * math.pi / 360)
bot.pose, bot.seen, bot.battery = (0.0, 0.0, 0.0), time.monotonic(), 80
bot.map, bot.bans, bot.goal, bot.path, bot.reroutes = explore.Map(), {}, (1.5, 0.0), [(1.5, 0.0)], 0
bot.mode, bot.until, bot.replan_t = 'backoff', 0.0, math.inf
bot.map.route_to = lambda pose, goal: [goal]
bot._search_step()
assert bot.goal == (1.5, 0.0) and bot.mode == 'go' and not bot.bans, (bot.mode, bot.goal, bot.bans)
bot.mode, bot.until, bot.seen = 'backoff', 0.0, time.monotonic()
bot.map.route_to = lambda pose, goal: None
bot._search_step()
assert (1.5, 0.0) in bot.bans and bot.mode == 'plan', (bot.mode, bot.bans)
print('bump keeps the goal ok')
web.shutdown(); rclpy.shutdown(); spin.join(5)
import sys; sys.stdout.flush()
os._exit(0)

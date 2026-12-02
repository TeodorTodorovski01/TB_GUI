"""Runs on the USB stick: save, carry on after a crash / after charging, end. Needs ROS: .ci/test.sh (or the Pi)."""
import math, os, tempfile, threading, time, types
import numpy as np
import rclpy
import runs, explore, server

runs.USB, runs.RAM = '/nonexistent', tempfile.mkdtemp()  # no stick: RAM fallback, in a temp dir here
base, where = runs.root()
assert where == 'RAM' and base == runs.RAM
r1 = runs.new(base, {'target': 'x'})
assert r1.endswith('run_001') and runs.is_open(r1) and runs.meta(r1)['target'] == 'x'
runs.save(r1, {'a': [1, 2]}, {'m': np.eye(3, dtype=bool), 'n': np.arange(4, dtype=np.int32)})
st, ar = runs.load(r1)
assert st == {'a': [1, 2]} and ar['m'].dtype == bool and ar['n'].tolist() == [0, 1, 2, 3]
runs.end(r1, 'found it', True)
assert not runs.is_open(r1) and runs.new(base, {}).endswith('run_002')
assert 'load' in runs.health()

# map moved: dock was at (0.05, 0.05, 0), now at (0.55, 0.25, +90 deg) -> a wall cell at (1.05, 0.05) goes to (0.55, 1.25)
m = explore.Map()
m.cell(0, 0)  # origin (0, 0)
m.hits[m.cell(1.05, 0.05)] = 15
f = m.moved((0.05, 0.05, 0.0), (0.55, 0.25, math.pi / 2))
assert np.allclose(f(1.05, 0.05), (0.55, 1.25))
assert m.hits[m.cell(0.55, 1.25)] == 15 and m.hits[m.cell(1.05, 0.05)] == 0 and m.hits.sum() == 15
print('runs + map moved ok')

# ---- the real Bot (not spinning: methods called directly, like the ROS thread would) ----
runs.RAM = tempfile.mkdtemp()
rclpy.init()
bot = server.bot = server.Bot()
bot.det_mode, bot.nnt, bot.names = 'nn', {'cls': [53], 'hist': [], 'cfg': {}}, {'nn': 'apple'}
bot.pose, bot.docked, bot.dock_pose = (0.0, 0.0, 0.0), False, (0.0, 0.0, 0.0)
settle = lambda: [t.join() for t in threading.enumerate() if t.name == 'run-save']  # saves: background thread

bot.start_search()
assert bot.run.endswith('run_001') and 'RAM only' in bot.status and bot.mode == 'spin'
bot.map.cell(0, 0)
bot.map.seen[100, 105] = True
bot.spots, bot.trail = [(0.5, 0.0)], explore.Trail((0.0, 0.0))
bot.trail.add(0.4, 0.0)
bot.save_run(); settle()

# server.py crash mid-search: everything in RAM gone, the robot (odom) is where it was
bot.map, bot.spots, bot.trail, bot.run, bot.dock_pose, bot.searching = explore.Map(), [], explore.Trail(), None, None, False
bot.scan_runs()
assert bot.run_info == {'name': 'run_001', 'open': True, 'same': True, 'where': 'RAM'}
bot.start_search()
assert bot.run.endswith('run_001') and bot.status.startswith('carrying on with run_001'), bot.status
assert bot.map.seen[100, 105] and bot.spots == [(0.5, 0.0)] and len(bot.trail.pts) == 2 and bot.mode == 'plan'
assert bot.dock_pose == (0.0, 0.0, 0.0)

# went home to charge, odom drifted: dock is now seen at (0.5, 0, 0) -> map moved 5 cells
bot.run_kind = 'battery'; bot.save_run(); settle()
bot.searching, bot.run, bot.dock_pose = False, None, (0.5, 0.0, 0.0)
bot.start_search()
assert bot.status.startswith('carrying on'), bot.status
assert bot.map.seen[100, 110] and not bot.map.seen[100, 105] and np.allclose(bot.spots, [(1.0, 0.0)])

# STOP while searching ends the run; the next Search starts run_002
bot.searching = True
bot.estop()
assert bot.run is None and not runs.is_open(os.path.join(runs.RAM, 'run_001'))
bot.start_search()
assert bot.run.endswith('run_002') and bot.mode == 'spin'

# robot far from where the run was saved (base restarted off the dock): no search; the user picks (New run)
bot.save_run(); settle()
bot.searching, bot.run, bot.dock_pose, bot.pose = False, None, None, (5.0, 0.0, 0.0)
bot.start_search()
assert not bot.searching and 'New run' in bot.status and runs.is_open(os.path.join(runs.RAM, 'run_002')), bot.status
bot.start_search(new=True)
assert bot.run.endswith('run_003') and not runs.is_open(os.path.join(runs.RAM, 'run_002'))

# charged: carries on by itself after a 10 s notice, only with the page open; STOP in the notice cancels
clock = [1000.0]
server.time = types.SimpleNamespace(monotonic=lambda: clock[0], sleep=time.sleep)
calls = []
bot.undock_then, bot.undock_c = calls.append, types.SimpleNamespace(server_is_ready=lambda: True)
bot.run_kind = 'battery'; bot.save_run(); settle()
bot.searching, bot.run, bot.docked, bot.battery, bot.seen = False, None, True, 85, clock[0]
bot.scan_runs(); bot.check_runs()
assert bot.auto_t == 1010.0 and 'in 10 s' in bot.status and not calls
clock[0] = 1011.0; bot.seen = clock[0]
bot.scan_runs(); bot.check_runs()
assert len(calls) == 1 and bot.auto_t is None
calls.clear(); clock[0] = 1020.0; bot.seen = clock[0]
bot.scan_runs(); bot.check_runs(); bot.estop(); settle()  # STOP during the notice
clock[0] = 1040.0; bot.seen = clock[0]
bot.scan_runs(); bot.check_runs()
assert not calls and bot.auto_t is None and runs.is_open(os.path.join(runs.RAM, 'run_003'))  # still open for Search
print('bot runs ok')

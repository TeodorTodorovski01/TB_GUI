"""Regressions for the /code-review findings on v1.1.0 (branch bugs). Needs ROS: .ci/test.sh."""
import math, os, tempfile, threading
import numpy as np
import rclpy
import runs, explore, server

runs.USB, runs.RAM = '/nonexistent', tempfile.mkdtemp()
rclpy.init()
bot = server.bot = server.Bot()
bot.det_mode, bot.nnt, bot.names = 'nn', {'cls': [53], 'hist': [], 'cfg': {}}, {'nn': 'apple'}
bot.pose, bot.docked, bot.dock_pose = (0.0, 0.0, 0.0), False, (0.0, 0.0, 0.0)
settle = lambda: [t.join() for t in threading.enumerate() if t.name == 'run-save']

# 1. a battery return homing on the beacon keeps the run's checked floor + look-arounds (saved and in memory)
bot.start_search()
bot.map.cell(0, 0)
bot.map.seen[100, 105] = True
bot.spots, bot.run_kind = [(0.5, 0.0)], 'battery'
bot.seek_home('test: homing')
assert not bot.map.seen.any() and bot.spots == [] and bot.homing  # homing explores for the beam on a clean slate
bot.spots.append((1.5, 1.5))  # a homing look-around: not a search spot
bot.save_run(); settle()
st, ar = runs.load(bot.run)
assert os.path.exists(os.path.join(os.path.dirname(bot.run), 'floor.npz'))  # saved floor map beside the runs
assert ar['seen'][100, 105] and ar['seen'].sum() == 1 and [tuple(p) for p in st['spots']] == [(0.5, 0.0)], st['spots']
bot.searching = False  # docked, charged: Search carries on with the live map
bot.start_search()
assert bot.status.startswith('carrying on'), bot.status
assert bot.map.seen[100, 105] and bot.spots == [(0.5, 0.0)] and bot.kept is None and not bot.homing
print('homing keeps the run: saved + restored ok')

# 2. robot on the grid's edge: the search stops (run stays open), not 'searched everywhere - not found'
calls = []
bot.stop_search = lambda m: calls.append(('stop', m))
bot.end_run = lambda *a, **k: calls.append(('end',) + a)
edge = bot.map.xy((explore.SIZE - 1, 100))
bot.pose, bot.mode, bot.homing = (edge[0], edge[1], 0.0), 'plan', False
bot.explore_step(0.0)
assert calls and calls[0][0] == 'stop' and 'edge of the map' in calls[0][1] and not any(c[0] == 'end' for c in calls), calls
del bot.stop_search, bot.end_run
print('grid edge: stops, run kept ok')

# 3. server.py restart with SLAM: the saved run (corrected frame, slam_r 0.5 m) comes back in the new frame (identity)
bot.searching, bot.homing, bot.pose = False, False, (0.0, 0.0, 0.0)
bot.start_search(new=True)
bot.slam_r, bot.pose, bot.dock_pose = (0.5, 0.0, 0.0), (0.5, 0.0, 0.0), (0.5, 0.0, 0.0)
bot.map.cell(0, 0)
bot.map.seen[100, 110] = True
bot.spots, bot.trail = [(1.0, 0.0)], explore.Trail((0.5, 0.0))
bot.save_run(); settle()
run = bot.run
bot.map, bot.spots, bot.trail, bot.run, bot.dock_pose, bot.searching = explore.Map(), [], explore.Trail(), None, None, False
bot.slam_r, bot.pose = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)  # restarted: raw odom, same physical spot
assert bot.resume(run).startswith('carrying on'), bot.status
assert bot.map.seen[100, 105] and not bot.map.seen[100, 110], np.argwhere(bot.map.seen)
assert np.allclose(bot.spots, [(0.5, 0.0)]) and np.allclose(bot.trail.pts[0], (0.0, 0.0)), (bot.spots, bot.trail.pts)
assert np.allclose(bot.dock_pose, (0.0, 0.0, 0.0)), bot.dock_pose
print('resume after restart: SLAM frame moved back ok')

# old run file (before 1.1.1, no slam_r): no shift
st, ar = runs.load(run)
st.pop('slam_r')
runs.save(run, st, ar, bot.save_seq + 1)
bot.map, bot.spots, bot.trail, bot.dock_pose = explore.Map(), [], explore.Trail(), None
bot.pose = (0.5, 0.0, 0.0)
assert bot.resume(run).startswith('carrying on') and bot.map.seen[100, 110] and np.allclose(bot.spots, [(1.0, 0.0)])
print('old run without slam_r: unchanged ok')

# 4. empty VERSION: no dangling ' - '
d = tempfile.mkdtemp()
open(os.path.join(d, 'VERSION'), 'w').close()
server.DIR = d
v = server.version()
assert not v.startswith('v') and not v.startswith(' - ') and not v.endswith(' - '), repr(v)
print(f'empty VERSION: {v!r} ok')

# 5. anthem on the robot buzzer: 3 verses ~115 s, valid Hz (uint16), rests 0
n = server.song_notes()
assert 110 < sum(d for _, d in n) < 120 and all(f == 0 or 200 < f < 1000 for f, _ in n) and all(d > 0 for _, d in n)
print(f'anthem: {len(n)} notes, {sum(d for _, d in n):.0f} s ok')
open(os.path.join(d, 'songs.json'), 'w').write('{"Test": {"bpm": 60, "times": 2, "notes": [[69, 1], [0, 1]]}}')
assert list(server.songs()) == ['Химна', 'Интернационала', 'Test'] and server.song_notes('Test') == [(440, 0.9), (0, 0.1), (0, 1.0)] * 2
open(os.path.join(d, 'songs.json'), 'w').write('{broken')
assert list(server.songs()) == ['Химна', 'Интернационала']  # a broken file: only the anthem, no crash
i = server.song_notes('Интернационала')
assert 70 < sum(d for _, d in i) < 85 and len(i) < 318, (len(i), sum(d for _, d in i))
print('songs.json: own songs listed, broken file ignored; Internationale ok')
rclpy.shutdown()

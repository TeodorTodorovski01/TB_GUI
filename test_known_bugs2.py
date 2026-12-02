"""Bugs found by the 2nd tester pass (exp/tester2, 2026-12-02, on 17b63cf). Each check asserts the CORRECT behaviour,
so this file fails until they are fixed; it is not in .ci/test.sh's default list. Run: .ci/test.sh test_known_bugs2.py"""
import json, math, os, socket, tempfile, threading, time, types, http.client
from http.server import ThreadingHTTPServer
import numpy as np
import rclpy
import runs, explore, server

fails = []


def check(name):
    def wrap(fn):
        try:
            fn()
            print('ok  ', name)
        except Exception as e:
            fails.append(name)
            print('FAIL', name, '-', type(e).__name__, e)
        return fn
    return wrap


runs.USB, runs.RAM = '/nonexistent', tempfile.mkdtemp()
rclpy.init()
bot = server.bot = server.Bot()
settle = lambda: [t.join() for t in threading.enumerate() if t.name == 'run-save']
to = lambda off, p: (off[0] + math.cos(off[2]) * p[0] - math.sin(off[2]) * p[1],
                     off[1] + math.sin(off[2]) * p[0] + math.cos(off[2]) * p[1], p[2] + off[2])


def fresh(pose=(0.0, 0.0, 0.0)):
    runs.RAM = tempfile.mkdtemp()
    bot.det_mode, bot.nnt, bot.names = 'nn', {'cls': [53], 'hist': [], 'cfg': {}}, {'nn': 'apple'}
    bot.pose, bot.docked, bot.dock_pose, bot.run, bot.searching, bot.returning = pose, False, (0.0, 0.0, 0.0), None, False, False
    bot.map, bot.spots, bot.trail, bot.pending_start, bot.dock_wait = explore.Map(), [], explore.Trail((0.0, 0.0)), None, False


@check('server.py:225 battery carry-on in the same session: map + spots re-anchored when the odom frame moved while docked')
def _():
    # flow 2 without a server restart: bot.run is still the run that went home, so start_search takes the
    # 'last == self.run' branch and keeps the live map in the OLD odom frame (resume()/Map.moved never runs)
    A, B = (0.0, 0.0, 0.0), (0.7, -0.4, math.radians(35))
    fresh(pose=to(A, (0.3, 0.0, 0.0)))
    bot.dock_pose = to(A, (0.0, 0.0, 0.0))
    bot.start_search(new=True); settle()
    bot.map.cell(0, 0)
    bot.map.static[bot.map.cell(*to(A, (2.0, 1.0, 0))[:2])] = True
    bot.spots = [to(A, (1.5, 1.0, 0))[:2]]
    bot.run_kind = 'battery'; bot.save_run(); settle()           # went home for a charge
    bot.searching, bot.returning = False, False                   # docked (Dock action done), run stays open
    bot.on_dock(types.SimpleNamespace(is_docked=True))
    bot.on_dock(types.SimpleNamespace(is_docked=True))
    bot.pose, bot.pose_t = to(B, (0.0, 0.0, 0.0)), time.monotonic()  # frame moved while charging, fresh odom
    bot.on_dock(types.SimpleNamespace(is_docked=False))          # undocked: dock pose in frame B
    assert np.allclose(bot.dock_pose, to(B, (0, 0, 0))), bot.dock_pose
    bot.start_search(); settle()
    assert bot.status.startswith('carrying on'), bot.status
    assert np.allclose(bot.spots, [to(B, (1.5, 1.0, 0))[:2]], atol=0.05), f'spots still in the old frame: {bot.spots}'
    c = bot.map.cell(*to(B, (2.0, 1.0, 0))[:2])
    assert bot.map.static[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2].any(), 'wall not moved to frame B'


@check('runs.py:28 root() called at once from runs_loop and the ROS thread (Search) never says RAM with a good stick')
def _():
    usb = tempfile.mkdtemp()
    real_mount, real_fsync = runs.os.path.ismount, runs.os.fsync
    runs.USB, runs.os.path.ismount = usb, (lambda p: p == usb or real_mount(p))
    runs.os.fsync = lambda fd: (time.sleep(0.003), real_fsync(fd))  # a USB stick's fsync takes a few ms
    got = []
    try:
        def hammer():
            for _ in range(150):
                got.append(runs.root()[1])
        ts = [threading.Thread(target=hammer) for _ in range(2)]
        [t.start() for t in ts]; [t.join() for t in ts]
    finally:
        runs.USB, runs.os.path.ismount, runs.os.fsync = '/nonexistent', real_mount, real_fsync
    assert got.count('RAM') == 0, f'{got.count("RAM")}/{len(got)} root() calls fell back to RAM (shared .probe file)'


# ---- web: needs the ROS thread spinning ----
fresh()
spin = threading.Thread(target=rclpy.spin, args=(bot,), daemon=True)
spin.start()
web = ThreadingHTTPServer(('127.0.0.1', 0), server.H)
threading.Thread(target=web.serve_forever, daemon=True).start()
bot.call(lambda: None)


def busy(sec):
    t = threading.Thread(target=lambda: bot.call(lambda: time.sleep(sec), timeout=sec + 5))
    t.start(); time.sleep(0.2)
    return t


@check('server.py:146 STOP while the ROS thread is busy > 3 s: the search must still end (estop job not dropped)')
def _():
    bot.call(lambda: None)
    bot.searching, bot.search_t, bot.seen, bot.run = True, time.monotonic(), time.monotonic(), None
    t = busy(4.0)
    c = http.client.HTTPConnection('127.0.0.1', web.server_port, timeout=10)
    c.request('GET', '/api/stop'); r = c.getresponse(); r.read()
    t.join(); bot.call(lambda: None)
    still = bot.searching
    bot.searching = False
    assert not still, f'STOP got {r.status} and the search carries on driving after the busy spell'


@check('server.py:1033 /api/capture while the ROS thread is busy: a 503 reply, not a dropped connection')
def _():
    t = busy(4.0)
    c = http.client.HTTPConnection('127.0.0.1', web.server_port, timeout=10)
    try:
        c.request('GET', '/api/capture'); r = c.getresponse(); r.read()
        code = r.status
    except (http.client.HTTPException, OSError) as e:
        code = type(e).__name__
    t.join()
    assert code == 503, code


@check('server.py:1078 /api/drive?x=nan must not drive at full speed (clamp(nan) = max)')
def _():
    sent = []
    real = bot.drive
    bot.drive = lambda x, z, free_reverse=False: sent.append((x, z))
    try:
        c = http.client.HTTPConnection('127.0.0.1', web.server_port, timeout=10)
        c.request('GET', '/api/drive?x=nan&z=nan'); r = c.getresponse(); r.read()
    finally:
        bot.drive = real
    assert r.status == 400 or all(x == 0 and z == 0 for x, z in sent), f'{r.status}, drove {sent}'


web.shutdown(); rclpy.shutdown(); spin.join(5)
print(f'{len(fails)} known bug(s) still there' if fails else 'all fixed')
import sys; sys.stdout.flush()
os._exit(1 if fails else 0)

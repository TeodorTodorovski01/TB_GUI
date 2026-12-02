"""Bugs found by the tester (exp/tester, 2026-12-02). Each check asserts the CORRECT behaviour, so this file fails
until they are fixed; it is not in .ci/test.sh's default list. Run: .ci/test.sh test_known_bugs.py"""
import errno, json, math, os, socket, tempfile, threading, time, http.client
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


def fresh(pose=(0.0, 0.0, 0.0)):
    """New RAM runs folder, bot set up as calibrated + undocked, nothing running."""
    runs.RAM = tempfile.mkdtemp()
    bot.det_mode, bot.nnt, bot.names = 'nn', {'cls': [53], 'hist': [], 'cfg': {}}, {'nn': 'apple'}
    bot.pose, bot.docked, bot.dock_pose, bot.run, bot.searching, bot.returning = pose, False, (0.0, 0.0, 0.0), None, False, False
    bot.map, bot.spots, bot.trail = explore.Map(), [], explore.Trail((0.0, 0.0))


@check('server.py:258 save_run: an older snapshot never overwrites a newer one (background writes race)')
def _():
    fresh(); bot.start_search()
    stale = 0
    for _ in range(100):
        bot.run_kind = 'old'; bot.save_run()
        bot.run_kind = 'new'; bot.save_run(); settle()
        stale += runs.load(bot.run)[0]['kind'] != 'new'
    assert stale == 0, f'older snapshot won {stale}/100 times'


@check('server.py:208 Search pressed again while searching: same run, breadcrumbs not doubled')
def _():
    fresh(); bot.start_search(); bot.start_search(); settle()  # double click: two queued /api/search
    assert sorted(os.listdir(runs.RAM)) == ['run_001'], os.listdir(runs.RAM)
    bot.trail = explore.Trail((0.0, 0.0)); bot.trail.add(0.4, 0.0); bot.trail.add(0.8, 0.0)
    bot.save_run(); settle()
    n = len(bot.trail.pts)
    bot.start_search(); settle()
    assert len(bot.trail.pts) == n, f'trail {n} -> {len(bot.trail.pts)} crumbs: {bot.trail.pts}'


@check('server.py:249 server.py crash after driving 2 m since the last save (< 30 s at search speed): carries on')
def _():
    fresh(); bot.start_search()
    bot.map.cell(0, 0); bot.spots = [(0.0, 0.0)]; bot.save_run(); settle()  # look-around done + saved
    run = bot.run
    # drove 2 m toward the next spot (11 s at 0.18 m/s), then server.py died before the next save
    bot.map, bot.spots, bot.trail, bot.run, bot.dock_pose, bot.searching = explore.Map(), [], explore.Trail(), None, None, False
    bot.pose = (2.0, 0.0, 0.0)
    bot.start_search(); settle()
    assert bot.run == run and bot.status.startswith('carrying on'), f'{bot.status}; old run ended: {not runs.is_open(run)}'


@check('runs.py:20 USB stick mounted but refusing writes (read-only / full): Search still starts (RAM fallback)')
def _():
    fresh()
    usb = tempfile.mkdtemp()
    real_mount, real_write = runs.os.path.ismount, runs._write

    def ro_write(run, name, data):
        if run.startswith(usb):
            raise OSError(errno.EROFS, 'Read-only file system')
        return real_write(run, name, data)
    runs.USB, runs.os.path.ismount, runs._write = usb, (lambda p: p == usb or real_mount(p)), ro_write
    try:
        bot.start_search(); settle()
        assert bot.searching, bot.status
    finally:
        runs.USB, runs.os.path.ismount, runs._write = '/nonexistent', real_mount, real_write


@check('server.py:642 STOP is not held up by a slow USB stick (background save holding runs._lock)')
def _():
    fresh(); bot.start_search(); settle()
    real = runs.os.fsync
    runs.os.fsync = lambda fd: (time.sleep(1.5), real(fd))
    try:
        bot.save_run(); time.sleep(0.2)  # background write now in fsync
        bot.searching = True
        t = time.monotonic(); bot.estop(); dt = time.monotonic() - t
        assert dt < 0.5, f'estop took {dt:.2f} s on the ROS thread'
    finally:
        settle(); runs.os.fsync = real


@check('explore.py:120 Map.moved keeps single-cell obstacles (chair legs) through a 30 deg turn')
def _():
    import random
    random.seed(3); lost = tot = 0
    for _ in range(50):
        m = explore.Map(); m.cell(0, 0)
        pts = [(random.uniform(-5, 5), random.uniform(-5, 5)) for _ in range(40)]
        for p in pts:
            m.static[m.cell(*p)] = True
        f = m.moved((0, 0, 0), (0.0, 0.0, math.radians(30)))
        for p in pts:
            c = m.cell(*f(*p)); tot += 1
            lost += not m.static[max(0, c[0] - 1):c[0] + 2, max(0, c[1] - 1):c[1] + 2].any()
    assert lost <= tot * 0.01, f'{lost}/{tot} obstacles gone after the warp'


# ---- web: needs the ROS thread spinning ----
fresh()
spin = threading.Thread(target=rclpy.spin, args=(bot,), daemon=True)
spin.start()
web = ThreadingHTTPServer(('127.0.0.1', 0), server.H)
threading.Thread(target=web.serve_forever, daemon=True).start()
bot.call(lambda: None)


@check('server.py:963 ROS thread busy > 3 s: the late route() must not write a 2nd reply into the keep-alive socket')
def _():
    c = http.client.HTTPConnection('127.0.0.1', web.server_port, timeout=10)
    threading.Thread(target=lambda: bot.call(lambda: time.sleep(4.0), timeout=10)).start()
    time.sleep(0.2)
    c.request('GET', '/api/wake'); r = c.getresponse(); r.read()
    assert r.status == 503, r.status
    time.sleep(2.5)  # busy job over, the queued route() ran
    c.request('GET', '/api/info'); r = c.getresponse(); b = r.read()
    json.loads(b)  # fails: got the stale /api/wake reply


@check('server.py:953 keep-alive replies are not delayed ~40 ms (Nagle: headers and body sent separately)')
def _():
    c = http.client.HTTPConnection('127.0.0.1', web.server_port, timeout=10)
    ts = []
    for _ in range(10):
        t = time.monotonic(); c.request('GET', '/api/info'); c.getresponse().read(); ts.append(time.monotonic() - t)
    assert sorted(ts)[5] < 0.02, f'median {sorted(ts)[5] * 1000:.0f} ms'


web.shutdown(); rclpy.shutdown(); spin.join(5)
print(f'{len(fails)} known bug(s) still there' if fails else 'all fixed')
import sys; sys.stdout.flush()
os._exit(1 if fails else 0)  # skip interpreter teardown (a spinning executor at exit aborts in C++)

"""Stress test: whole search + return in a furnished room - dining table and chairs (thin legs the LiDAR only sees
now and then), coffee table, desk, couch, bin, floor lamp, a low shoe only the IR / bumper notice, a nook.
Runs the server's real search / return / bump code; bumps don't fail at once (the real robot backs off), they are
counted. Wheel odometry drifts (wheels 1.5 % off, turns 3 % off: the robot's pose slowly leaves the truth, as on the
real robot without SLAM). Prints a score line; asserts the limits (few bumps, back at the dock)."""
import os, sys, subprocess
if 'STRESS_DRIFT' not in os.environ:  # both: as with SLAM (no drift), and the robot on its own (drift)
    for d in ('0', '1'):
        print(f'-- odometry drift {"on (no SLAM)" if d == "1" else "off (SLAM on the PC)"}', flush=True)
        if subprocess.run([sys.executable, __file__], env={**os.environ, 'STRESS_DRIFT': d}).returncode:
            sys.exit(1)
    sys.exit(0)
import math, random, types
import numpy as np
import server, explore

server.time = types.SimpleNamespace(monotonic=None)
clock = [0.0]
server.time.monotonic = lambda: clock[0]
random.seed(3)
np.random.seed(3)

N, AMIN, INC = 720, -math.pi, 2 * math.pi / 720
R = 0.171


def box(cx, cy, w, d):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - d / 2, cy + d / 2
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


def legs(cx, cy, w, d, s=0.035):
    return [box(cx + sx * (w / 2 - s), cy + sy * (d / 2 - s), s, s) for sx in (-1, 1) for sy in (-1, 1)]


WALLS = box(0, 0, 6.0, 5.0) + [((1.8, -2.5), (1.8, -1.2))]
DOCK = (-2.75, 0.0)  # dock's front face, IR beam toward +x
SOLID = box(-1.0, -2.1, 2.0, 0.7) + box(2.55, -2.05, 0.35, 0.35) + box(-2.85, 0.0, 0.2, 0.3)  # couch, bin, dock
THIN = (legs(0.6, 0.8, 1.4, 0.8, 0.05)                                       # dining table
        + sum([legs(x, y, 0.42, 0.42) for x, y in ((0.25, 0.15), (0.95, 0.15), (0.25, 1.45), (0.95, 1.45), (-0.4, 0.8))], [])
        + legs(-1.0, -1.1, 1.0, 0.5) + legs(2.3, 1.95, 1.2, 0.55, 0.04) + legs(2.3, 1.3, 0.42, 0.42)  # coffee table, desk, its chair
        + [box(-2.0, 1.9, 0.03, 0.03)])                                       # floor lamp pole
LOW = box(1.4, -0.7, 0.25, 0.1)                                               # shoe: below the LiDAR
PHYS = WALLS + SOLID + sum(THIN, []) + LOW


def cast(x, y, angles, segs):
    a = np.asarray(segs, float)
    p, q = a[:, 0], a[:, 1]
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
    ex, ey = (q - p)[:, 0][None], (q - p)[:, 1][None]
    den = dx * ey - dy * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((p[:, 0][None] - x) * ey - (p[:, 1][None] - y) * ex) / den
        u = ((p[:, 0][None] - x) * dy - (p[:, 1][None] - y) * dx) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1), t, np.inf)
    return t.min(axis=1)


def clearance(x, y):
    a = np.asarray(PHYS, float)
    p, e = a[:, 0], a[:, 1] - a[:, 0]
    t = np.clip(((x - p[:, 0]) * e[:, 0] + (y - p[:, 1]) * e[:, 1]) / (e ** 2).sum(1), 0, 1)
    return float(np.hypot(p[:, 0] + t * e[:, 0] - x, p[:, 1] + t * e[:, 1] - y).min())


START = (-2.3, 0.0, 0.0)
truth = list(START)  # where the robot really is; bot.pose = what its odometry says
DRIFT = (1.015, 1.03) if os.environ.get('STRESS_DRIFT', '1') == '1' else (1.0, 1.0)
LEG_SEEN = float(os.environ.get('STRESS_LEGS', '0.4'))
bot = types.SimpleNamespace(
    pose=START, map=explore.Map(), mode='spin', spun=0.0, last_yaw=0.0, turn=1.0, searching=True, returning=False,
    following=False, status='', cmd=(0.0, 0.0), trail=explore.Trail(START[:2]), spots=[], path=[], goal=None, bans={},
    route=[], ir={}, _pts=(None, None), beacon={}, dock_vis=False, beacon_yaw=None, deaf_until=0.0, seek_t=0.0,
    replan_t=0.0, prog=None, kroute=None, kplan_t=0.0, homing=False, kept=None, nav2_go=lambda *a: None, nav2_goal=None, cbans={}, ck=0, pick_t=0.0, blocked=None, scan=None, steer_w=None, stop_k=-1, hold_until=0.0, fast=False, seek=False, seen=1e12,
    frame=np.zeros((250, 250, 3), np.uint8), battery=None, search_t=0.0, bumps=0, hz=None, until=0.0, crumbs=[],
    get_logger=lambda: types.SimpleNamespace(info=lambda m: None, warn=lambda m: None),
    run=None, save_run=lambda *a: None, end_run=lambda *a, **k: None, blobs=lambda f: [])
for name in ('reroute', 'explore_step', 'start_return', 'return_step', '_return_step', 'pick_crumb', 'go_to', 'points',
             'ir_view', '_search_step', 'on_hazard', 'link_lost', 'seek_step', 'heard', 'dock_bearing', 'seek_home'):
    if hasattr(server.Bot, name):
        setattr(bot, name, types.MethodType(getattr(server.Bot, name), bot))
for name in [n for n in dir(server.Bot) if n.startswith('nav_') or n.startswith('route_')]:  # helpers added later
    setattr(bot, name, types.MethodType(getattr(server.Bot, name), bot))
bot.drive = lambda x, z, free_reverse=False: setattr(bot, 'cmd', (x, z))
docked = []
bot.act = lambda client, goal: docked.append(bot.pose) or True
bot.dock_c = None
bot.stop_search = lambda msg: (setattr(bot, 'searching', False), setattr(bot, 'returning', False), setattr(bot, 'status', msg), bot.drive(0, 0))
BUMP_FRAMES = [(1.0, 'bump_left'), (0.5, 'bump_front_left'), (0.0, 'bump_front_center'), (-0.5, 'bump_front_right'), (-1.0, 'bump_right')]


O = server.IrOpcode


def beam(x, y, th):
    """Fake dock beacon like test_search_sim: buoys within 2.5 m and 60 deg of the beam, line of sight, front receiver."""
    rx, ry = x - DOCK[0], y - DOCK[1]
    d, a, to = math.hypot(rx, ry), math.atan2(ry, rx), math.atan2(-ry, -rx)
    if d > 2.5 or abs(a) > math.radians(60) or cast(x, y, np.array([to]), WALLS + SOLID[:-4])[0] < d - 0.05:
        return None, False, d
    red, green = a < math.radians(12), a > -math.radians(12)
    code = (O.CODE_IR_BUOY_BOTH if red and green else O.CODE_IR_BUOY_RED if red else O.CODE_IR_BUOY_GREEN) + (d < 0.6)
    return code, abs(explore.angle_diff(to, th)) < math.radians(12), d


def ir_read(x, y, th):
    out = {}
    for k, a in server.IR_DIR.items():
        sx, sy = x + R * math.cos(th + a), y + R * math.sin(th + a)
        d = float(cast(sx, sy, np.array([th + a]), PHYS)[0])  # at bumper height: legs, couch, shoe - all of it
        out[k] = 10.9 / (d + 0.02) ** 2 if d < 0.35 else 5.0
    return out


bumps = {'search': 0, 'return': 0}


def tick(phase, dt=0.1):
    x, y, th = truth
    seen = WALLS + SOLID + sum([l for l in THIN if random.random() < LEG_SEEN], [])  # thin legs: only now and then
    r = cast(x, y, AMIN + np.arange(N) * INC + server.LIDAR_YAW + th, seen) + np.random.normal(0, 0.005, N)
    bot.scan = types.SimpleNamespace(ranges=r.tolist(), angle_min=AMIN, angle_increment=INC, range_min=0.15, range_max=12.0)
    bot.map.update(bot.pose, bot.scan.ranges, AMIN, INC, server.LIDAR_YAW)
    if not bot.returning:
        bot.trail.add(bot.pose[0], bot.pose[1], bot.map.clear)
    bot.ir = ir_read(x, y, th)
    code, front, d = beam(x, y, th)
    if code:
        bot.beacon[(code, O.SENSOR_OMNI)] = clock[0]
        if front:
            bot.beacon[(code, O.SENSOR_DIRECTIONAL_FRONT)] = clock[0]
    bot.dock_vis = bool(code) and front and d < 1.2
    v, w = bot.cmd
    nx, ny, nth = x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt
    ox, oy, oth = bot.pose  # odometry: the wheels' idea of the same move
    odo = (ox + v * DRIFT[0] * math.cos(oth) * dt, oy + v * DRIFT[0] * math.sin(oth) * dt, oth + w * DRIFT[1] * dt)
    clock[0] += dt
    if clearance(nx, ny) <= R:  # bumper: stays put, the Create3 reports which side
        hit = min(BUMP_FRAMES, key=lambda f: abs(explore.angle_diff(th + f[0], math.atan2(ny - y, nx - x) if v >= 0 else th)))
        bumps[phase] += 1
        bot.on_hazard(types.SimpleNamespace(detections=[types.SimpleNamespace(
            type=server.HazardDetection.BUMP, header=types.SimpleNamespace(frame_id=hit[1]))]))
        truth[2], bot.pose = nth, (ox, oy, odo[2])
    else:
        truth[:], bot.pose = [nx, ny, nth], odo


for k in range(9000):  # search: up to 900 s, then Return to dock as a user would
    if bot.returning or not bot.searching:
        break
    bot._search_step()
    tick('search')
t_search = clock[0]
checked = (bot.map.seen & bot.map.free).sum() / max(1, bot.map.free.sum())
print(f'stress search: {t_search:.0f} s, {len(bot.spots)} look-arounds, camera checked {checked:.0%}, '
      f'{bumps["search"]} bumps, "{bot.status}"')
if not bot.returning:
    assert bot.searching and DRIFT != (1.0, 1.0), bot.status  # without drift it must finish by itself
    assert bot.start_return('test: Return to dock pressed')
bot.end_run = lambda *a, **k: None
for k in range(6000):  # return: up to 600 s (ends with homing on the beacon when it hears it)
    if docked:
        break
    if bot.returning:
        bot._return_step()
    elif bot.searching:
        bot._search_step()
    else:
        break
    tick('return')
t_ret = clock[0] - t_search
code, front, home = beam(*truth)
print(f'stress return: {t_ret:.0f} s, {bumps["return"]} bumps, {home:.2f} m from the dock, beam {code}, "{bot.status}"')
assert docked and code and home < 1.5, ('not home', home, code, bot.status)  # the Create3 Dock action works from there
assert bumps['search'] <= 2 and bumps['return'] <= 1, bumps  # old code: 4 bumps on the way home, or stuck 4.6 m away
assert checked > (0.75 if DRIFT == (1.0, 1.0) else 0.55), checked  # drift smears the map: SLAM's job

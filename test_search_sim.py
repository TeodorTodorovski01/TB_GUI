"""Run the real search state machine (server.Bot) on a simulated robot in a 4 x 4 m room. Needs ROS (run on the Pi)."""
import math, types
import numpy as np
import server, explore
import os
FAST = os.environ.get('FAST') == '1'  # Fast map: one quick turn per look-around, no holds
server.time = types.SimpleNamespace(monotonic=None)  # replaced below by sim time

W = 2.0  # room is -2..2 m in x and y
N, AMIN, INC = 720, -math.pi, 2 * math.pi / 720
R = 0.17  # Create3 radius: touching anything closer = a bump = test fails
# room walls + a box (chair / bin) + a half wall: static things the old search got stuck on
SEGS = [((-W, -W), (W, -W)), ((W, -W), (W, W)), ((W, W), (-W, W)), ((-W, W), (-W, -W)),
        ((0.6, -0.9), (1.1, -0.9)), ((1.1, -0.9), (1.1, -0.4)), ((1.1, -0.4), (0.6, -0.4)), ((0.6, -0.4), (0.6, -0.9)),
        ((-2.0, 0.9), (-0.7, 0.9))]


def cast(x, y, angles, segs):
    """Range along each angle to the nearest segment (numpy, all rays x all segments at once)."""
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


def clearance(x, y, segs):
    """Distance from the robot centre to the nearest segment."""
    best = math.inf
    for (ax, ay), (bx, by) in segs:
        ex, ey = bx - ax, by - ay
        t = clamp01(((x - ax) * ex + (y - ay) * ey) / (ex * ex + ey * ey))
        best = min(best, math.hypot(ax + t * ex - x, ay + t * ey - y))
    return best


clamp01 = lambda v: max(0.0, min(1.0, v))
bot = types.SimpleNamespace(pose=(0.0, 0.0, 0.0), map=explore.Map(), dock_vis=False, beacon={}, kroute=None, kplan_t=0.0, homing=False, kept=None, nav2_go=lambda *a: None, nav2_goal=None, seek=False, mode='spin', spun=0.0, last_yaw=0.0, turn=1.0,
                            searching=True, returning=False, status='', cmd=(0.0, 0.0), trail=explore.Trail((0.0, 0.0)),
                            spots=[], path=[], goal=None, bans={}, route=[], ir={}, _pts=(None, None), scan=None, steer_w=None,
                            get_logger=lambda: types.SimpleNamespace(info=lambda m: None),
                            run=None, save_run=lambda *a: None, end_run=lambda *a, **k: None,  # runs: test_runs.py
                            stop_k=-1, hold_until=0.0, fast=FAST)
for name in ('reroute', 'explore_step', 'start_return', 'return_step', 'pick_crumb', 'go_to', 'points', 'ir_view', 'nav_points', 'seek_home', 'heard'):
    setattr(bot, name, types.MethodType(getattr(server.Bot, name), bot))
bot.drive = lambda x, z: setattr(bot, 'cmd', (x, z))
bot.stop_search = lambda msg: (setattr(bot, 'searching', False), setattr(bot, 'returning', False), setattr(bot, 'status', msg), bot.drive(0, 0))
clock = [0.0]
server.time.monotonic = lambda: clock[0]  # sim time drives the bot's timers
plans, real_plan = [0], bot.map.plan
bot.map.plan = lambda *a, **k: (plans.__setitem__(0, plans[0] + 1), real_plan(*a, **k))[1]


def tick(segs, dt=0.1):
    """One control step: scan, map, crumbs, camera view, then move the robot by the command it sent."""
    x, y, th = bot.pose
    ranges = cast(x, y, AMIN + np.arange(N) * INC + server.LIDAR_YAW + th, segs)
    bot.scan = types.SimpleNamespace(ranges=ranges.tolist(), angle_min=AMIN, angle_increment=INC)
    bot.map.update(bot.pose, bot.scan.ranges, AMIN, INC, server.LIDAR_YAW)
    bot.trail.add(x, y, bot.map.clear)
    bot.map.see(bot.pose, server.HFOV)
    v, w = bot.cmd
    bot.pose = (x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt)
    clock[0] += dt
    c = clearance(bot.pose[0], bot.pose[1], segs)
    assert c > R, f'bumped into something at {bot.pose[:2]} ({c:.2f} m), status: {bot.status}'
    return c


closest, goals, holds = math.inf, [], [0]
walker = lambda t: [((-1.6 + 0.5 * (t - 30), -1.5), (-1.3 + 0.5 * (t - 30), -1.5))] if 30 < t < 36 else []  # person crosses
for k in range(9000):  # up to 900 s: the search should finish by itself well before
    bot.explore_step(clock[0])
    holds[0] += bot.mode == 'spin' and bot.cmd == (0.0, 0.0) and 'holding' in bot.status
    if bot.goal and (not goals or goals[-1] != bot.goal):
        goals.append(bot.goal)
    if bot.returning:
        break
    assert bot.searching, bot.status
    closest = min(closest, tick(SEGS + walker(clock[0])))
    if 50 < clock[0] < 50.1:
        on = [bot.map.static[bot.map.cell(-1.5 + 0.1 * i, -1.5)] for i in range(25)]
        assert not any(on), 'person walking by was remembered as an obstacle'
spots = bot.spots
assert holds[0] == 0 if FAST else holds[0] >= 18 * len(spots), f'look-around holds: {holds[0]} hold steps (fast={FAST})'
print(f'look-arounds: {len(spots)} at {[(round(a, 1), round(b, 1)) for a, b in spots]}, {plans[0]} plans')
checked = (bot.map.seen & bot.map.free).sum() / max(1, bot.map.free.sum())
print(f'search finished after {clock[0]:.0f} s: "{bot.status}", camera checked {checked:.0%} of the floor')
assert bot.returning and 'searched everywhere' in bot.status, bot.status
assert checked > 0.85, checked
print(f'{len(goals)} goals for {len(spots)} look-arounds')
assert len(goals) <= len(spots) + 2, 'goal switching'  # each goal driven to and looked around at
assert plans[0] < 2 * len(spots) + 5, 'planning in a loop'  # the old bug: hundreds of plans, robot standing still
box = bot.map.cell(0.85, -0.65)
assert bot.map.static[box[0] - 3:box[0] + 4, box[1] - 3:box[1] + 4].any(), 'the box should be on the map for good'
# --- return home crumb by crumb; a person steps onto the way after 3 s and stays there
docked = []
bot.dock_c, bot.act = 'dock', lambda c, g: docked.append(c) or True
far, t0, person = math.hypot(bot.pose[0], bot.pose[1]), clock[0], None
for k in range(4000):
    if person is None and clock[0] - t0 > 3.0 and bot.crumbs:
        # 0.4 m wide, 0.5 m ahead of the robot across its way to the crumb it heads for
        x, y, _ = bot.pose
        tx, ty = bot.crumbs[bot.ck]
        a = math.atan2(ty - y, tx - x)
        cx, cy, nx, ny = x + 0.5 * math.cos(a), y + 0.5 * math.sin(a), -math.sin(a) * 0.2, math.cos(a) * 0.2
        if clearance(cx, cy, SEGS) > 0.45:
            person = [((cx - nx, cy - ny), (cx + nx, cy + ny))]
            print(f'person steps in at ({cx:.1f}, {cy:.1f})')
    bot.dock_vis = math.hypot(*bot.pose[:2]) < 1.0  # the Create3 sees the dock (no beacon in this room)
    bot.return_step()
    if docked:
        break
    assert bot.returning, bot.status
    closest = min(closest, tick(SEGS + (person or [])))
home = math.hypot(bot.pose[0], bot.pose[1])
facing = abs(explore.angle_diff(math.atan2(-bot.pose[1], -bot.pose[0]), bot.pose[2]))
print(f'return: started {far:.2f} m from the dock, docked after {clock[0] - t0:.0f} s at {home:.2f} m, facing error {facing:.2f} rad')
assert docked and explore.Trail.DOCK_GAP - 0.3 < home < 1.0 and facing < 0.15  # crumb reached within 25 cm
print(f'closest to anything: {closest:.2f} m (body radius {R}), last: {bot.status}')
# drive view: a gap 1 m straight ahead is drawn as a red line in the middle columns of the camera picture
fake = types.SimpleNamespace(gaps=lambda: [((1.0, 0.15), (1.0, -0.15))])
img = server.Bot.render_drive(fake, np.zeros((250, 250, 3), np.uint8))
ys, xs = np.nonzero((img[..., 2] > 200) & (img[..., 1] < 50))
assert len(xs) and 150 < xs.mean() < 350 and 250 < ys.mean() < 400, (xs.mean(), ys.mean())  # centre, a bit below the horizon
print(f'HFOV {math.degrees(server.HFOV):.1f} deg')
print('ok')
# reverse limit: 10 cm without driving forward, unless free_reverse (drive page); forward resets it
sent = []
rb = types.SimpleNamespace(pose=(0.0, 0.0, 0.0), rev_from=None, nav2_goal=None, status='', pub=types.SimpleNamespace(publish=sent.append),
                           get_clock=lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: server.TwistStamped().header.stamp)))
drive = lambda x, free=False: (server.Bot.drive(rb, x, 0.0, free), sent[-1].twist.linear.x)[1]
assert drive(-0.1) == -0.1
rb.pose = (-0.05, 0.0, 0.0); assert drive(-0.1) == -0.1
rb.pose = (-0.11, 0.0, 0.0); assert drive(-0.1) == 0.0 and 'reverse limit' in rb.status
assert drive(-0.1, free=True) == -0.1  # drive page
assert drive(0.1) == 0.1 and rb.rev_from is None  # forward resets
assert drive(-0.1) == -0.1
print('reverse limit ok')
# lost connection to the page: pause (stand still, keep searching), carry on when it's back; long: home (below)
lb = types.SimpleNamespace(seen=100.0, searching=True, returning=False, following=False, seek=False, status='', cmd=None)
lb.drive = lambda x, z: setattr(lb, 'cmd', (x, z))
lb.stop_search = lambda msg: (setattr(lb, 'searching', False), setattr(lb, 'status', msg))
assert server.Bot.link_lost(lb, 101.0) is False
assert server.Bot.link_lost(lb, 105.0) is True and lb.searching and lb.cmd == (0.0, 0.0) and 'paused' in lb.status
lb.seen = 106.0
assert server.Bot.link_lost(lb, 106.5) is False and lb.searching  # page back: carries on
print('link loss ok')
# IR: something close front-left -> slower and pushed to the right; very close -> marked on the map
ib = types.SimpleNamespace(ir={'front_center_left': 900, 'right': 0}, pose=(0.0, 0.0, 0.0), map=explore.Map())
ib.map.cell(0.0, 0.0)
slow, push = server.Bot.ir_view(ib)
assert slow < 0.3 and push < -0.2, (slow, push)
assert not ib.map.bumps.any()
ib.ir = {'front_center_left': 2000}
server.Bot.ir_view(ib)
assert ib.map.bumps[ib.map.cell(0.25, 0.0)], 'very close IR reading should mark the map'
ib.ir = {'side_left': 400}
assert server.Bot.ir_view(ib)[0] == 1.0  # a side sensor (wall alongside) doesn't slow it down
print('ir ok')
# battery: charge speed and time to full / left, from current and charge (Ah)
bb = types.SimpleNamespace(amps=None, charging=False)
msg = lambda cur, ch: types.SimpleNamespace(percentage=ch / 1.684, current=cur, power_supply_status=0, voltage=14.3, charge=ch, capacity=1.684)
server.time.monotonic = lambda: 0.0
server.Bot.on_battery(bb, msg(0.3, 0.334))
w, eta = server.Bot.battery_eta(bb)
assert w == 4.3 and eta == 270, (w, eta)  # 1.35 Ah missing at 0.3 A = 4.5 h
server.time.monotonic = lambda: 3.0
server.Bot.on_battery(bb, msg(-1.0, 0.334))  # one jumpy reading barely moves the 30 s average
assert server.Bot.battery_eta(bb)[0] > 0
bb.amps = -0.5
w, eta = server.Bot.battery_eta(bb)
assert w < 0 and eta == 40, (w, eta)  # 0.334 Ah at 0.5 A
print('battery eta ok')

# battery drop-down: health = full capacity / design (spec 1.8 Ah when the base sends none), per-cell voltage, NaN-safe
nan = float('nan')
bh = types.SimpleNamespace(bat_msg=types.SimpleNamespace(design_capacity=nan, capacity=1.62, charge=1.2, voltage=15.6,
                                                       current=-1.1, cell_voltage=[], temperature=nan, power_supply_health=1))
h = server.Bot.battery_health(bh)
assert h['soh'] == 90 and h['grade'] == 'good' and h['design_spec'] and h['cell_v'] == 3.9 and h['watts'] == -17.2
assert h['temp'] is None and h['bms'] == 'good' and h['wh_left'] == 17.3
bh.bat_msg.capacity, bh.bat_msg.design_capacity = 1.0, 2.0
assert server.Bot.battery_health(bh)['grade'] == 'replace' and not server.Bot.battery_health(bh)['design_spec']
assert server.Bot.battery_health(types.SimpleNamespace()) is None
print('battery health ok')
# standby: docked + idle 120 s -> LiDAR off, camera unsubscribed; page action wakes; off the dock always awake
calls = []
cl = lambda name: types.SimpleNamespace(service_is_ready=lambda: True, srv_name=name, call_async=lambda r: calls.append(name))
server.cpu_governor = lambda g: calls.append(g)
pb = types.SimpleNamespace(asleep=False, scan_t=math.inf, motor_t=0.0, check_runs=lambda: None, run=None, docked=True, searching=False, returning=False, standby=False, active_t=0.0, img_sub='sub', odom_sub='sub', on_odom=None,
                           frame='f', scan='s', status='', lidar_c={False: cl('stop'), True: cl('start')},
                           create_subscription=lambda *a: 'sub', destroy_subscription=lambda s: calls.append('unsub'),
                           get_logger=lambda: types.SimpleNamespace(info=lambda m: None, warn=lambda m: None), on_image=None)
for name in ('power_step', 'wake', 'set_power'):
    setattr(pb, name, types.MethodType(getattr(server.Bot, name), pb))
server.time.monotonic = lambda: clock[0]  # the battery test above swapped the clock
clock[0] = 100.0
pb.active_t = 70.0  # page used 30 s ago
pb.power_step(); assert not pb.standby
clock[0] = 131.0
pb.power_step(); assert pb.standby and calls == ['stop', 'unsub', 'unsub', 'powersave'] and pb.img_sub is pb.odom_sub is None and pb.frame is None
pb.power_step(); assert len(calls) == 4  # once
pb.wake(); assert not pb.standby and calls[-2:] == ['start', 'ondemand'] and pb.img_sub == pb.odom_sub == 'sub'
clock[0] = 180.0
pb.power_step(); assert not pb.standby  # woken 49 s ago
clock[0] = 200.0
pb.power_step(); assert pb.standby
pb.docked = False  # undocked with the Create3 button
pb.power_step(); assert not pb.standby
pb.active_t = clock[0]  # drove around using the page, then docks: sleeps at once
pb.trail, pb.route, pb.pose = None, None, (0.0, 0.0, 0.0)
server.Bot.on_dock(pb, types.SimpleNamespace(is_docked=True, dock_visible=False))
pb.power_step(); assert pb.standby
print('standby ok')
pb.docked, pb.active_t = False, clock[0]  # Sleep button off the dock: standby at once, the next action wakes it
pb.wake(); pb.power_step(); assert not pb.standby
pb.asleep = True; pb.power_step(); assert pb.standby
pb.power_step(); assert pb.standby  # stays asleep although undocked
pb.wake(); pb.power_step(); assert not pb.standby and not pb.asleep
print('sleep ok')
pb.scan_t, pb.motor_t, n = clock[0] - 10.0, 0.0, len(calls)  # awake, but no scans for 10 s: LiDAR motor restarted
pb.power_step(); assert calls[n:] == ['start'], calls[n:]
pb.power_step(); assert len(calls) == n + 1, 'not again within 10 s'
pb.scan_t = math.inf
print('silent LiDAR restarted ok')
# --- Find dock: the same search, target = the dock's IR beam (fake receiver like .ci/demo_robot.py); start out of range
O = server.IrOpcode
DOCK = (-1.95, 1.45)  # front face, beam toward +x, above the half wall (y 0.9)
DSEG = SEGS + [((-1.95, 1.3), (-1.95, 1.6))]


def beam(x, y, th):
    rx, ry = x - DOCK[0], y - DOCK[1]
    d, a, to = math.hypot(rx, ry), math.atan2(ry, rx), math.atan2(-ry, -rx)
    if d > 2.5 or abs(a) > math.radians(60) or cast(x, y, np.array([to]), SEGS)[0] < d - 0.05:
        return None, False, d
    red, green = a < math.radians(12), a > -math.radians(12)
    code = (O.CODE_IR_BUOY_BOTH if red and green else O.CODE_IR_BUOY_RED if red else O.CODE_IR_BUOY_GREEN) + (d < 0.6)
    return code, abs(explore.angle_diff(to, th)) < math.radians(12), d


docked.clear()
bot.map, bot.pose, bot.mode, bot.spun, bot.last_yaw, bot.path, bot.bans = explore.Map(), (1.4, -1.4, 0.0), 'spin', 0.0, 0.0, [], {}
bot.beacon, bot.seek, bot.seek_t, bot.dock_vis, bot.searching, bot.returning, bot.deaf_until = {}, True, 0.0, False, True, False, 0.0
bot.replan_t, bot.prog = 0.0, None
bot.beacon_yaw = None
for name in ('seek_step', 'heard', 'dock_bearing', 'beacon_band', 'on_opcode'):
    setattr(bot, name, types.MethodType(getattr(server.Bot, name), bot))
bot.end_run = lambda *a, **k: docked.append(a)
t0 = clock[0]
assert beam(*bot.pose)[0] is None, 'starts out of the beam'
for k in range(9000):
    code, front, d = beam(*bot.pose)
    if code:
        bot.beacon[(code, O.SENSOR_OMNI)] = clock[0]
        if front:
            bot.beacon[(code, O.SENSOR_DIRECTIONAL_FRONT)] = clock[0]
    bot.dock_vis = bool(code) and front and d < 1.2
    bot.seek_step(clock[0])
    if docked:
        break
    assert bot.searching, bot.status
    tick(DSEG)
code, front, d = beam(*bot.pose)
print(f'find dock: "{bot.status}" after {clock[0] - t0:.0f} s, {d:.2f} m from the dock, beam {code}, facing it {front}')
assert 'dock found' in bot.status and code and front and d < 1.5 and not bot.seek
print('find dock ok')
# --- target distance (search stops TARGET_GAP from the bumper): LiDAR, or the blob's bottom edge on the floor
tg = types.SimpleNamespace(frame=np.zeros((250, 250, 3), np.uint8), lidar=lambda b, h: math.inf)
f = 125 / math.tan(server.HFOV / 2)
d = 0.30 + server.BUMPER - server.CAM_X  # ball on the floor 30 cm in front of the bumper: bottom edge this row
row = 125 + f * server.CAM_Z / d
assert abs(server.Bot.target_gap(tg, 0.0, (100, row - 60, 60, 60)) - 0.30) < 0.01
assert server.Bot.target_gap(tg, 0.0, (100, 40, 60, 60)) == math.inf  # above the horizon, LiDAR nothing: unknown
tg.lidar = lambda b, h: 0.30 + server.BUMPER - server.LIDAR_X  # tall thing: LiDAR says 30 cm, camera row says far
assert abs(server.Bot.target_gap(tg, 0.0, (100, 60, 60, 70)) - 0.30) < 0.01
print('target gap ok')
# calibration box from the page's query: kept inside the picture, junk -> default
assert server.box_q({'bx': ['0.99'], 'by': ['0'], 'bs': ['0.2']}) == (0.9, 0.1, 0.2)
assert server.box_q({'bx': ['nan'], 'by': ['0.5'], 'bs': ['0.2']}) == server.box_q({}) == (0.5, 0.5, server.vision.BOX)
print('box query ok')
# blue band only where the dock's IR comes from
bot.beacon.clear(); bot.beacon_yaw = None; bot.pose = (0.0, 0.0, 0.0)
img = np.zeros((250, 250, 3), np.uint8); bot.beacon_band(img); assert not img.any(), 'nothing heard: no band'
bot.on_opcode(types.SimpleNamespace(opcode=O.CODE_IR_BUOY_BOTH, sensor=O.SENSOR_OMNI))
img = np.zeros((250, 250, 3), np.uint8); bot.beacon_band(img)
assert img[-1].any(axis=1).all() and not img[-10].any(), 'omni only: thin full-width line'
bot.on_opcode(types.SimpleNamespace(opcode=O.CODE_IR_BUOY_BOTH, sensor=O.SENSOR_DIRECTIONAL_FRONT))
img = np.zeros((250, 250, 3), np.uint8); bot.beacon_band(img)
assert img[-5, 125].any() and not img[-5, 10].any() and not img[-5, 240].any(), 'ahead: segment in the middle'
clock[0] += 1.0; bot.pose = (0.0, 0.0, -0.2)  # turned right 11 deg: dock now left of centre
bot.on_opcode(types.SimpleNamespace(opcode=O.CODE_IR_BUOY_BOTH, sensor=O.SENSOR_OMNI))
img = np.zeros((250, 250, 3), np.uint8); bot.beacon_band(img)
cols = np.nonzero(img[-5].any(axis=1))[0]
assert cols.mean() < 110, f'dock to the left: segment left of centre ({cols.mean():.0f})'
bot.pose = (0.0, 0.0, -1.5)  # dock far to the left, out of view: wedge at the left edge
img = np.zeros((250, 250, 3), np.uint8); bot.beacon_band(img)
assert img[-2, 5].any() and not img[-2, 245].any()
print('beacon band ok')
# SLAM correction from the PC: no jump when it starts, applied while it runs, kept when the PC goes, no jump on return
def slam_msg(x, y, th):
    return types.SimpleNamespace(pose=types.SimpleNamespace(position=types.SimpleNamespace(x=x, y=y),
                                 orientation=types.SimpleNamespace(x=0.0, y=0.0, z=math.sin(th / 2), w=math.cos(th / 2))))


near = lambda a, b: all(abs(p - q) < 1e-6 for p, q in zip(a, b))
assert near(server.compose(server.inverse((1.0, 2.0, 0.7)), (1.0, 2.0, 0.7)), (0, 0, 0))
sb = types.SimpleNamespace(slam_r=(0.0, 0.0, 0.0), slam_c0=(0.0, 0.0, 0.0), slam_t=-1e9,
                           get_logger=lambda: types.SimpleNamespace(info=lambda m: None))
sb.on_slam = types.MethodType(server.Bot.on_slam, sb)
sb.on_slam(slam_msg(5.0, 3.0, 1.0)); assert near(sb.slam_r, (0, 0, 0)), 'SLAM starts: pose stays put'
clock[0] += 0.2; sb.on_slam(slam_msg(5.0, 3.0, 1.1)); assert abs(sb.slam_r[2] - 0.1) < 1e-6, 'drift correction applied'
kept = sb.slam_r
clock[0] += 60.0; sb.on_slam(slam_msg(-2.0, 1.0, 0.3)); assert near(sb.slam_r, kept), 'PC back with a new map: no jump'
clock[0] += 0.2; sb.on_slam(slam_msg(-2.0, 1.0, 0.35)); assert abs(sb.slam_r[2] - (kept[2] + 0.05)) < 1e-6
print('slam correction ok')

# --- Follow person: a person walks 3 m ahead then turns left; the robot keeps ~1 m behind, never bumps; lost -> stops
def ray_circle(x, y, ang, cx, cy, r):
    dx, dy = np.cos(ang), np.sin(ang)
    b = dx * (cx - x) + dy * (cy - y); c = (cx - x) ** 2 + (cy - y) ** 2 - r * r; disc = b * b - c
    t = b - np.sqrt(np.maximum(disc, 0))
    return np.where((disc > 0) & (t > 0), t, np.inf)


BOXES = []  # low furniture: the LiDAR sees it, the camera sees over it
room = [((-6, -6), (6, -6)), ((6, -6), (6, 6)), ((6, 6), (-6, 6)), ((-6, 6), (-6, -6))]
fb = types.SimpleNamespace(pose=(0.0, 0.0, 0.0), frame=np.zeros((250, 250, 3), np.uint8), scan=None, mode='follow', turn=1.0,
                           until=0.0, following=True, follow_box=None, follow_seen=0.0, follow_t0=clock[0], nnb=(0.0, [], []),
                           ir={}, _pts=(None, None), status='', cmd=(0.0, 0.0), seen=1e12, map=explore.Map(), steer_w=None,
                           follow_p=None, follow_path=[], follow_plan_t=0.0, follow_route_until=0.0,
                           follow_prog=(0.0, (0.0, 0.0)), follow_arrived=0.0, battery=None,
                           get_logger=lambda: types.SimpleNamespace(info=lambda m: None, warn=lambda m: None))
for name in ('follow_step', 'lidar', 'points', 'ir_view', 'link_lost', 'follow_route', 'go_to', 'start_follow', 'nav_points'):
    setattr(fb, name, types.MethodType(getattr(server.Bot, name), fb))
fb.drive = lambda x, z: setattr(fb, 'cmd', (x, z))
fb.stop_search = lambda msg: (setattr(fb, 'following', False), setattr(fb, 'status', msg), fb.drive(0, 0))
FF = 125 / math.tan(server.HFOV / 2)


def follow_tick(person, dt=0.1, segs=None):
    segs = segs or room
    x, y, th = fb.pose
    ang = AMIN + np.arange(N) * INC + server.LIDAR_YAW + th
    r = cast(x, y, ang, segs)
    if person:
        r = np.minimum(r, ray_circle(x, y, ang, *person, 0.18))
    fb.scan = types.SimpleNamespace(ranges=r.tolist(), angle_min=AMIN, angle_increment=INC, range_min=0.15, range_max=12.0)
    fb.map.update(fb.pose, fb.scan.ranges, AMIN, INC, server.LIDAR_YAW)
    dets = []
    if person:
        dx, dy = person[0] - x, person[1] - y
        pf, pl = dx * math.cos(th) + dy * math.sin(th), -dx * math.sin(th) + dy * math.cos(th)
        cu, hw = 125 - FF * pl / pf, FF * 0.22 / pf
        x0, x1 = max(0, int(cu - hw)), min(250, int(cu + hw))
        top, foot = max(0, int(125 - FF * 1.456 / pf)), min(250, int(125 + FF * 0.244 / pf))
        seen = float(cast(x, y, np.array([math.atan2(dy, dx)]), [sg for sg in segs if sg not in BOXES])[0]) > math.hypot(dx, dy)
        if pf > 0.3 and x1 > x0 and seen:  # walls hide them; low boxes (45 cm) don't
            dets = [(server.PERSON, 0.9, (x0, top, x1 - x0, foot - top))]
    fb.nnb = (clock[0], [], dets)
    fb.follow_step()
    v, w = fb.cmd
    fb.pose = (x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt)
    clock[0] += dt


gaps = []
for k in range(450):  # 45 s: 20 s along +x at 0.15 m/s, then 25 s along +y
    t = k * 0.1
    p = (2.0 + 0.15 * min(t, 20.0), 0.0 + 0.15 * max(0.0, t - 20.0))
    follow_tick(p)
    gaps.append(math.hypot(p[0] - fb.pose[0], p[1] - fb.pose[1]))
assert fb.following, fb.status
assert min(gaps) > 0.6, f'got too close: {min(gaps):.2f} m'
assert 0.8 < gaps[-1] < 1.6, f'not keeping up: {gaps[-1]:.2f} m behind at the end'
print(f'follow: {gaps[-1]:.2f} m behind after the turn (closest {min(gaps):.2f} m), status "{fb.status}"')
for k in range(300):  # person gone: drives to where they were, looks around, stops FOLLOW_LOST after that
    follow_tick(None)
assert not fb.following and 'lost' in fb.status, fb.status
print('follow lost -> stopped ok')
fb.start_follow(); fb.pose, fb.map = (0.0, 0.0, 0.0), explore.Map()  # (the lost test drove it to the room's edge)
fb.following, fb.follow_t0, fb.mode = True, clock[0], 'follow'  # lost on the right, comes back on the far left: found again
fb.follow_box, fb.follow_seen = (230, 0, 20, 250), clock[0] - 3.0
x, y, th = fb.pose
follow_tick((x + 2.0 * math.cos(th + 0.3), y + 2.0 * math.sin(th + 0.3)))
assert fb.status.startswith('following'), fb.status
print('follow: person back at the other edge is picked up ok')

# --- Network lost: search pauses, then goes home after LINK_HOME; return / Find dock / follow carry on
lb = types.SimpleNamespace(seen=clock[0], following=False, returning=False, seek=False, searching=True, status='', cmd=None,
                           run_kind='searching', saved=0)
lb.link_lost = types.MethodType(server.Bot.link_lost, lb)
lb.drive = lambda x, z: setattr(lb, 'cmd', (x, z))
lb.save_run = lambda *a: setattr(lb, 'saved', lb.saved + 1)
lb.start_return = lambda msg: (setattr(lb, 'returning', True), setattr(lb, 'searching', False), setattr(lb, 'status', msg)) and True
lb.stop_search = lambda msg: setattr(lb, 'status', msg)
t0 = clock[0]
assert not lb.link_lost(t0 + 1.0), 'page there'
assert lb.link_lost(t0 + 5.0) and lb.cmd == (0.0, 0.0) and lb.status.startswith('paused'), lb.status
assert lb.link_lost(t0 + 11.0) and lb.returning and 'going home' in lb.status and lb.run_kind == 'network' and lb.saved == 1
assert not lb.link_lost(t0 + 30.0), 'heading home: keeps going without the page'
lb.returning, lb.seek = False, True
assert not lb.link_lost(t0 + 30.0), 'Find dock: keeps going'
lb.seek, lb.following = False, True
assert not lb.link_lost(t0 + 300.0), 'follow person: keeps following'
lb.start_return = lambda msg: False; lb.following = False
lb.link_lost(t0 + 11.0); assert 'no trail home' in lb.status, lb.status
print('network lost rules ok')

# follow: person closer than 1 m -> stands still, never backs up
fb.following, fb.follow_t0, fb.mode, fb.follow_box, fb.follow_seen = True, clock[0], 'follow', None, 0.0
x, y, th = fb.pose
follow_tick((x + 0.5 * math.cos(th), y + 0.5 * math.sin(th)))
assert fb.cmd[0] == 0.0, f'backed up / drove: {fb.cmd}'
print('follow: person at 0.5 m -> stands still ok')

# --- Follow with the map: a low box between robot and person -> goes round it, doesn't wait behind it or bump it
box = [((1.0, -0.4), (1.0, 0.4)), ((1.0, 0.4), (1.4, 0.4)), ((1.4, 0.4), (1.4, -0.4)), ((1.4, -0.4), (1.0, -0.4))]
BOXES[:] = box
fb.map, fb.pose, fb._pts = explore.Map(), (0.0, 0.0, 0.0), (None, None)
fb.start_follow()
segs, clear, modes = room + box, [], set()
for k in range(400):
    follow_tick((3.0, 0.0), segs=segs)
    modes.add(fb.status.split(' (')[0])
    clear.append(float(cast(fb.pose[0], fb.pose[1], np.linspace(0, 2 * math.pi, 72, endpoint=False), segs).min()))
gap = math.hypot(3.0 - fb.pose[0], fb.pose[1])
assert fb.following, fb.status
assert min(clear) > 0.17, f'bumped the box: {min(clear):.2f} m'
assert gap < 1.7, f'stuck behind the box: {gap:.2f} m from the person, {modes}'
print(f'follow round a box: {gap:.2f} m from the person, closest to the box {min(clear) - 0.171:.2f} m, {sorted(modes)}')

# --- Out of sight round a wall corner: drives to where they were last seen and finds them again
wall = [((1.5, 0.6), (1.5, 3.0))]  # tall wall: hides the person
BOXES[:] = []
fb.map, fb.pose, fb._pts = explore.Map(), (0.0, 0.0, 0.0), (None, None)
fb.start_follow()
segs, found_again, gone = room + wall, False, False
for k in range(500):
    t = k * 0.1
    follow_tick((2.2, min(0.15 * t, 1.2)), segs=segs)  # walks up behind the wall's end and waits there
    if fb.status.startswith('follow: going to where'):
        gone = True
    if gone and fb.status.startswith('following'):
        found_again = True
assert fb.following, fb.status
gap = math.hypot(2.2 - fb.pose[0], 1.2 - fb.pose[1])
assert gap < 1.7 and fb.status.startswith('following'), (gap, fb.status)
print(f'follow round a corner: {gap:.2f} m from the person behind the wall end (lost them on the way: {gone}), "{fb.status}"')

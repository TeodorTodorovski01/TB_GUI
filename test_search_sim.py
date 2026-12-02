"""Run the real search state machine (server.Bot) on a simulated robot in a 4 x 4 m room. Needs ROS (run on the Pi)."""
import math, types
import numpy as np
import server, explore

W = 2.0  # room is -2..2 m in x and y
N, AMIN, INC = 720, -math.pi, 2 * math.pi / 720


def wall_dist(x, y, a):
    """Distance from (x, y) along angle a to the room walls."""
    c, s = math.cos(a), math.sin(a)
    return min([(W - x) / c if c > 1e-9 else math.inf, (-W - x) / c if c < -1e-9 else math.inf,
                (W - y) / s if s > 1e-9 else math.inf, (-W - y) / s if s < -1e-9 else math.inf])


bot = types.SimpleNamespace(pose=(0.0, 0.0, 0.0), map=explore.Map(), mode='spin', spun=0.0, last_yaw=0.0, turn=1.0,
                            searching=True, returning=False, status='', cmd=(0.0, 0.0), trail=explore.Trail((0.0, 0.0)), spots=[],
                            path=[], last_block=None, route=[])
bot.drive = lambda x, z: setattr(bot, 'cmd', (x, z))
bot.stop_search = lambda msg: (setattr(bot, 'searching', False), setattr(bot, 'status', msg), bot.drive(0, 0))
bot.start_return = lambda msg: server.Bot.start_return(bot, msg)
bot.lidar = lambda b, half: min(wall_dist(bot.pose[0], bot.pose[1], bot.pose[2] + b + d) for d in np.linspace(-half, half, 7))
step = lambda now: server.Bot.explore_step(bot, now)

closest, dt = math.inf, 0.1
for k in range(6000):  # up to 600 s: the search should finish by itself well before
    x, y, th = bot.pose
    ranges = [wall_dist(x, y, AMIN + i * INC + server.LIDAR_YAW + th) for i in range(N)]
    bot.map.update(bot.pose, ranges, AMIN, INC, server.LIDAR_YAW)
    bot.trail.add(x, y, bot.map.clear)
    bot.map.see(bot.pose, server.HFOV)
    step(k * dt)
    if bot.returning:
        break
    assert bot.searching, bot.status
    v, w = bot.cmd
    if v > 0:
        assert bot.lidar(0.0, math.radians(25)) >= 0.45 - 0.15 * dt, 'drove at a close wall'
    bot.pose = (x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt)
    closest = min(closest, W - max(abs(bot.pose[0]), abs(bot.pose[1])))
spots = bot.spots
print(f'look-arounds: {len(spots)} at {[(round(a, 1), round(b, 1)) for a, b in spots]}')
checked = (bot.map.seen & bot.map.free).sum() / max(1, bot.map.free.sum())
print(f'search finished after {k * dt:.0f} s: "{bot.status}", camera checked {checked:.0%} of the floor')
assert bot.returning and 'searched everywhere' in bot.status, bot.status
assert checked > 0.85, checked
# --- return home along the breadcrumbs, then hand over to the Dock action
docked = []
bot.dock_c, bot.act = 'dock', lambda c, g: docked.append(c) or True
assert bot.route, 'empty route'
far = math.hypot(bot.pose[0], bot.pose[1])
for k in range(2000):
    x, y, th = bot.pose
    server.Bot.return_step(bot)
    if docked:
        break
    assert bot.returning, bot.status
    v, w = bot.cmd
    if v > 0:
        assert bot.lidar(0.0, math.radians(25)) >= server.RETURN_CLEAR - 0.2 * dt, 'drove at a close wall'
    bot.pose = (x + v * math.cos(th) * dt, y + v * math.sin(th) * dt, th + w * dt)
    closest = min(closest, W - max(abs(bot.pose[0]), abs(bot.pose[1])))
home = math.hypot(bot.pose[0], bot.pose[1])
facing = abs(explore.angle_diff(math.atan2(-bot.pose[1], -bot.pose[0]), bot.pose[2]))
print(f'return: started {far:.2f} m from the dock, docked after {k * dt:.0f} s at {home:.2f} m, facing error {facing:.2f} rad')
assert docked and explore.Trail.DOCK_GAP - 0.2 < home < 1.0 and facing < 0.15
visited = bot.map.visited.sum() * explore.RES ** 2
print(f'closest to a wall: {closest:.2f} m, visited area: {visited:.1f} m2 of 16, last: {bot.status}')
assert closest > 0.2, closest
# drive view: a gap 1 m straight ahead is drawn as a red line in the middle columns of the camera picture
fake = types.SimpleNamespace(gaps=lambda: [((1.0, 0.15), (1.0, -0.15))])
img = server.Bot.render_drive(fake, np.zeros((250, 250, 3), np.uint8))
ys, xs = np.nonzero((img[..., 2] > 200) & (img[..., 1] < 50))
assert len(xs) and 150 < xs.mean() < 350 and 250 < ys.mean() < 400, (xs.mean(), ys.mean())  # centre, a bit below the horizon
print(f'HFOV {math.degrees(server.HFOV):.1f} deg')
print('ok')
# reverse limit: 10 cm without driving forward, unless free_reverse (drive page); forward resets it
sent = []
rb = types.SimpleNamespace(pose=(0.0, 0.0, 0.0), rev_from=None, status='', pub=types.SimpleNamespace(publish=sent.append),
                           get_clock=lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: server.TwistStamped().header.stamp)))
drive = lambda x, free=False: (server.Bot.drive(rb, x, 0.0, free), sent[-1].twist.linear.x)[1]
assert drive(-0.1) == -0.1
rb.pose = (-0.05, 0.0, 0.0); assert drive(-0.1) == -0.1
rb.pose = (-0.11, 0.0, 0.0); assert drive(-0.1) == 0.0 and 'reverse limit' in rb.status
assert drive(-0.1, free=True) == -0.1  # drive page
assert drive(0.1) == 0.1 and rb.rev_from is None  # forward resets
assert drive(-0.1) == -0.1
print('reverse limit ok')
# lost connection to the page: pause (stand still, keep searching), carry on when it's back, give up after 60 s
lb = types.SimpleNamespace(seen=100.0, searching=True, returning=False, status='', cmd=None)
lb.drive = lambda x, z: setattr(lb, 'cmd', (x, z))
lb.stop_search = lambda msg: (setattr(lb, 'searching', False), setattr(lb, 'status', msg))
assert server.Bot.link_lost(lb, 101.0) is False
assert server.Bot.link_lost(lb, 105.0) is True and lb.searching and lb.cmd == (0.0, 0.0) and 'paused' in lb.status
lb.seen = 106.0
assert server.Bot.link_lost(lb, 106.5) is False and lb.searching  # page back: carries on
assert server.Bot.link_lost(lb, 170.0) is True and not lb.searching
print('link loss ok')

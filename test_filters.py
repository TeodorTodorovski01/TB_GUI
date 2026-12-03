"""filters.py: noisy fixes -> steady estimate; misses ridden out; ramp never delays a stop."""
import math, random
from filters import TargetTrack, fuse, ramp

random.seed(1)
H = math.radians(42)
t = TargetTrack(H)
true = (2.0, 0.5)
t.update((0, 0, 0), None); assert not t.on
errs = []
for k in range(40):  # robot drives toward it along x; fixes noisy, 1 in 4 frames missed, one wild outlier
    pose = (k * 0.03, 0.0, 0.05 * math.sin(k / 3))
    dx, dy = true[0] - pose[0], true[1] - pose[1]
    r = math.hypot(dx, dy) + random.gauss(0, 0.03 + 0.05 * math.hypot(dx, dy) ** 2)
    b = math.atan2(dy, dx) - pose[2] + random.gauss(0, 0.03)
    if k == 20:
        r = 0.4  # reflection: way off
    t.update(pose, None if k % 4 == 3 else (-b / (H / 2), r))
    if k > 2:
        assert t.on, k  # single misses never drop the track
        errs.append(math.dist(t.xy, true))
assert max(errs[10:]) < 0.12 and errs[-1] < 0.06, (max(errs[10:]), errs[-1])
e, r = t.aim((1.0, 0.0, 0.0))
assert abs(r - math.hypot(1.0, 0.5)) < 0.08 and e < 0  # target is left: err negative
for k in range(5):
    t.update((1.0, 0.0, 0.0), None)
assert not t.on  # gone for good after ~5 frames
t.reset(); t.update((0, 0, 0), (0.1, math.inf)); assert not t.on; t.update((0, 0, 0), (0.1, math.inf)); assert t.on
assert t.aim((0, 0, 0)) == (0.1, math.inf)  # no range yet: raw bearing

assert fuse(1.0, 0.02 ** 2, 1.1, 0.08 ** 2) < 1.01  # agree: trust the precise one
assert fuse(1.0, 1, 2.0, 1) == 1.0 and fuse(math.inf, 1, 0.7, 1) == 0.7

assert ramp(0.15, 0.0, 0.05) == 0.0 and ramp(0.15, 0.05, 0.05) == 0.05  # slowing / stopping: at once
assert ramp(0.0, 0.15, 0.05) == 0.05 and ramp(0.5, -0.5, 0.3) == -0.3  # speeding up / flip: gradual
print('filters ok')

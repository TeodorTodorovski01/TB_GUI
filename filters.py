"""Small state filters for noisy real-world sensors (all O(1) per update, no numpy).

TargetTrack  the search target in the odom frame. Targets don't move, so each camera/LiDAR fix is averaged by a
             static Kalman filter (fixes further away count less: range error grows ~ distance squared); odometry
             carries the estimate while the robot turns or drives, so the aim doesn't jump with every frame.
             A hit/miss belief with hysteresis rides out a few missed or false frames instead of flipping between
             'drive to it' and 'look around'.
fuse         inverse-variance average of two distance readings that agree; the smaller one if they don't.
ramp         acceleration limit for velocity commands: speeding up / reversing direction is gradual, slowing is
             immediate (never delays a stop).
"""
import math


def fuse(a, va, b, vb, agree=0.15):
    """Two distances with variances -> one. Disagree by more than `agree` m: the smaller (something in between)."""
    if math.isinf(a) or math.isinf(b) or abs(a - b) > agree:
        return min(a, b)
    return (a / va + b / vb) / (1 / va + 1 / vb)


def ramp(old, new, step):
    """Next command toward `new`, changing by at most `step`; slowing down (same sign, smaller) is not limited."""
    if new * old >= 0 and abs(new) <= abs(old):
        return new
    base = old if new * old > 0 else 0.0  # direction change: brake to 0 at once, then speed up gradually
    return base + max(-step, min(step, new - base))


class TargetTrack:
    START, KEEP = 0.7, 0.25  # belief to start tracking (2 hits in a row) / to keep it (~4 missed frames)
    HIT, MISS = 0.5, 0.75    # each hit closes half the gap to 1; each miss keeps 75 %
    Q = 1e-4                 # m^2 per fix: odometry drift, so old fixes slowly count less

    def __init__(self, hfov):
        self.hfov = hfov
        self.reset()

    def reset(self):
        self.p, self.locked, self.xy, self.var, self.err, self.out = 0.0, False, None, 0.0, 0.0, 0

    @property
    def on(self):
        return self.locked

    def update(self, pose, fix):
        """One camera frame. fix: None (not seen) or (err, r): err = image x offset -1..1 (+ = right), r = m from the
        robot centre (inf = unknown)."""
        if fix is None:
            self.p *= self.MISS
            if self.p < self.KEEP:
                self.locked = False
                if self.p < 0.05:
                    self.xy = None
            return
        self.p += self.HIT * (1 - self.p)
        self.locked = self.locked or self.p >= self.START
        self.err, r = fix
        if math.isinf(r):
            return
        x, y, yaw = pose
        a = yaw - self.err * self.hfov / 2
        z, vz = (x + r * math.cos(a), y + r * math.sin(a)), (0.03 + 0.05 * r * r) ** 2
        if self.xy is not None and math.dist(z, self.xy) > 0.3 + 3 * math.sqrt(self.var + vz):
            self.out += 1  # outlier (reflection, the wrong blob): ignored, unless it keeps saying so
            if self.out < 3:
                return
            self.xy = None
        self.out = 0
        if self.xy is None:
            self.xy, self.var = z, vz
        else:
            k = self.var / (self.var + vz)
            self.xy = (self.xy[0] + k * (z[0] - self.xy[0]), self.xy[1] + k * (z[1] - self.xy[1]))
            self.var = (1 - k) * self.var
        self.var += self.Q

    def aim(self, pose):
        """(err, r) to steer by, from the estimate and where the robot is now; r inf if never measured."""
        if self.xy is None:
            return self.err, math.inf
        x, y, yaw = pose
        dx, dy = self.xy[0] - x, self.xy[1] - y
        b = math.atan2(math.sin(math.atan2(dy, dx) - yaw), math.cos(math.atan2(dy, dx) - yaw))
        return -b / (self.hfov / 2), math.hypot(dx, dy)

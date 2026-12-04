"""LiDAR + odometry grid map and coverage search: go look where the camera hasn't looked yet."""
import math
from collections import deque
import heapq
import cv2
import numpy as np

RES, SIZE = 0.1, 200  # 10 cm cells, 20 x 20 m around the first pose
VIEW, SCALE = 80, 8   # map window: 8 x 8 m around the robot, drawn at 640 x 640 px (the page shows it ~600 px wide)
HIT, CAP = 3, 15      # a hit adds 3, each scan that sees through the cell takes 1: a wall stays, a person who
                      # walked away is gone after ~2 s of the robot looking there (LiDAR ~8 scans/s)
STATIC_SCANS = 30     # occupied for this many scans in a row (~4 s) -> a fixed thing (chair, table, wall): permanent
CLEAR_SCANS = 40      # a permanent cell only goes after the LiDAR saw clearly through it for this many scans (~5 s)
FREE_INF = 3.0        # m, a beam with no return counts as open this far
FREE_MAX = 5.0        # m: free space (and fading) only traced this far, in 10 cm steps - keeps a scan update cheap
SEE_RANGE = 1.0       # m the camera counts as checked: small things are only reliably detected this close
MAX_GO = 3.0          # m of driving: next look-around spot is picked within this, further only if nothing is left near
INFLATE = 2           # cells: the robot centre keeps 20 cm from walls (Create3 radius 17 cm)
LEG_CELLS = 3         # occupied blobs this small (cells) = a chair / table leg or a pole: the LiDAR sees them only now
LEG_PAD = 1           # and then and the bumper hits them, so they get a cell extra: robot centre ~30 cm off a leg, so
                      # a chair's legs (~40 cm apart) close up, a table's long side (~1.3 m) stays open
RECENT = 20           # scans (~2.5 s): a cell hit this recently still counts for driving, even if the last scans missed it
DRIVEN_COST, NEW_COST = 1.0, 5.0  # return route: per cell it has driven / floor it only saw (route_known)
FLOOR = ('static', 'free', 'visited')  # layers kept between runs (saved floor map): fixed walls, floor, driven floor
EDGE = 20             # cells (2 m): the robot this close to the grid's edge -> the grid moves along (recenter)
DONE_GAIN = 0.3       # m2: when no reachable spot shows more unchecked floor than this, the search is over


class Map:
    def __init__(self):
        self.hits = np.zeros((SIZE, SIZE), np.uint8)  # LiDAR evidence per cell: + when hit, - when seen through
        self.bumps = np.zeros((SIZE, SIZE), bool)  # bumper / cliff spots: the LiDAR can't see these, so they stay
        self.visited = np.zeros((SIZE, SIZE), bool)  # under the robot
        self.hit_n = np.full((SIZE, SIZE), -10 ** 6, np.int32)  # scan number of the last hit (nav_walls: RECENT)
        self._nav = (None, None)
        self.free = np.zeros((SIZE, SIZE), bool)  # LiDAR has seen through it: floor that exists
        self.seen = np.zeros((SIZE, SIZE), bool)  # the camera has looked at it (this search)
        self.origin = None  # odom (x, y) at the map centre
        self.off = (0, 0)  # cells the grid has moved since it was made (recenter): (rows, cols)
        # two layers, like long/short-term costmaps: hits = what the LiDAR sees now (people walking by fade in ~2 s);
        # static = things that stayed put for STATIC_SCANS. Static cells are remembered when out of LiDAR range or
        # out of sight, and only cleared after CLEAR_SCANS clear looks through them (someone who stood still, left)
        self.static = np.zeros((SIZE, SIZE), bool)
        self.occ_n = np.zeros((SIZE, SIZE), np.int32)  # scan number the cell became occupied (0 = it isn't)
        self.sclear = np.zeros((SIZE, SIZE), np.uint8)  # clear looks through a static cell, in a row
        self.n = 0  # scans so far

    def cell(self, x, y):
        if self.origin is None:
            self.origin = (x, y)
        i, j = int((y - self.origin[1]) / RES + SIZE / 2), int((x - self.origin[0]) / RES + SIZE / 2)
        return (i, j) if 0 <= i < SIZE and 0 <= j < SIZE else None

    def update(self, pose, ranges, angle_min, inc, lidar_yaw):
        """pose = (x, y, yaw) in odom; scan angles are in the LiDAR frame, turned lidar_yaw from the robot."""
        x, y, th = pose
        c = self.cell(x, y)
        if c is None or min(c[0], c[1], SIZE - 1 - c[0], SIZE - 1 - c[1]) < EDGE:
            self.recenter(x, y)
            c = self.cell(x, y)
        if c:
            self.visited[max(0, c[0] - 2):c[0] + 3, max(0, c[1] - 2):c[1] + 3] = True
        r = np.asarray(ranges, float)
        a = angle_min + inc * np.arange(len(r)) + lidar_yaw + th
        ok = np.isfinite(r) & (r > 0.15) & (r < 8.0)
        # seen through = free now: every cell a beam crosses before its hit (no return = open for FREE_INF m).
        # Stops 1.5 cells short so a beam grazing a wall doesn't wipe the wall. People who walked off fade out.
        reach = np.where(ok, r - 1.5 * RES, np.where(np.isposinf(r), FREE_INF, 0.0))
        t = np.arange(RES, FREE_MAX, RES)
        on = t[None, :] < reach[:, None]
        through = self._add(x + (np.cos(a)[:, None] * t)[on], y + (np.sin(a)[:, None] * t)[on], -1)
        hit = self._add(x + r[ok] * np.cos(a[ok]), y + r[ok] * np.sin(a[ok]), HIT)
        self.free |= through
        self.n += 1
        self.hit_n[hit] = self.n
        occ = self.hits >= 2
        self.occ_n[~occ] = 0
        self.occ_n[occ & (self.occ_n == 0)] = self.n
        # hit in this scan too: a person's cells hidden behind something stay occupied but are not seen - not furniture
        self.static |= occ & hit & (self.n - self.occ_n >= STATIC_SCANS)
        clear = through & ~hit & self.static  # looked through a fixed thing without hitting it
        self.sclear[clear] = np.minimum(self.sclear[clear], 254) + 1
        self.sclear[hit] = 0
        gone = self.sclear >= CLEAR_SCANS
        self.static[gone], self.sclear[gone] = False, 0

    def _add(self, xs, ys, d):
        """hits += d once per cell (clamped 0..CAP) for the odom points xs, ys."""
        i = ((ys - self.origin[1]) / RES + SIZE / 2).astype(int)
        j = ((xs - self.origin[0]) / RES + SIZE / 2).astype(int)
        inb = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE)
        m = np.zeros((SIZE, SIZE), bool)
        m[i[inb], j[inb]] = True
        self.hits[m] = np.clip(self.hits[m].astype(int) + d, 0, CAP)
        return m

    def recenter(self, x, y):
        """Move the grid so (x, y) is in its middle: the map follows the robot past 10 m. What ends up more than
        SIZE/2 behind is dropped; odom points (crumbs, spots, goals) don't change."""
        di, dj = round((y - self.origin[1]) / RES), round((x - self.origin[0]) / RES)
        for k, v in vars(self).items():
            if isinstance(v, np.ndarray):
                setattr(self, k, shift(v, di, dj, -10 ** 6 if k == 'hit_n' else 0))
        self.origin = (self.origin[0] + dj * RES, self.origin[1] + di * RES)
        self.off = (self.off[0] + di, self.off[1] + dj)
        self._nav = (None, None)

    def add_floor(self, arrays, origin, old, new):
        """Lay a saved floor map onto this one: FLOOR layers of a grid centred at origin, made when the dock was at
        pose old; the dock is at pose new now. Saved walls the LiDAR now sees through still clear (CLEAR_SCANS)."""
        m = Map()
        m.origin = self.origin  # treat it as this grid: the origins' difference goes into the dock pose instead
        for k in FLOOR:
            setattr(m, k, arrays[k].astype(bool))
        dx, dy = origin[0] - self.origin[0], origin[1] - self.origin[1]
        m.moved((old[0] - dx, old[1] - dy, old[2]), new)
        for k in FLOOR:
            setattr(self, k, getattr(self, k) | getattr(m, k))
        self._nav = (None, None)

    def walls(self):
        return (self.hits >= 2) | self.static | self.bumps

    def nav_walls(self):
        """walls() for driving: plus cells hit in the last RECENT scans (a thin leg missed by the last few scans is still
        there), and small blobs (legs, poles) padded by LEG_PAD - a chair's legs close up into one block instead of
        gaps the robot tries to squeeze through. Cached per scan."""
        key = (self.n, int(np.count_nonzero(self.bumps)), int(np.count_nonzero(self.static)))  # cheap next to the rest
        if self._nav[0] == key:
            return self._nav[1]
        w = self.walls() | (self.n - self.hit_n < RECENT)
        pads = self.bumps.copy()
        k, lab, st, _ = cv2.connectedComponentsWithStats(w.astype(np.uint8), connectivity=8)
        small = np.nonzero(st[1:, cv2.CC_STAT_AREA] <= LEG_CELLS)[0] + 1
        if len(small):
            legs = np.isin(lab, small).astype(np.uint8)
            pads |= cv2.dilate(legs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * LEG_PAD + 1,) * 2)) > 0
            w = w | pads
        self._nav, self.pads = (key, w), pads
        return w

    def near_points(self, pose, r=1.2):
        """Padded legs and bump marks within r m as points in the robot frame (fwd, left), for the live steering:
        a leg the current scan happens to miss, or a low thing only the bumper / IR found, still blocks the way."""
        self.nav_walls()
        c = self.cell(pose[0], pose[1])
        if c is None:
            return np.zeros(0), np.zeros(0)
        k = int(r / RES) + 1
        i0, j0 = max(0, c[0] - k), max(0, c[1] - k)
        ii, jj = np.nonzero(self.pads[i0:c[0] + k + 1, j0:c[1] + k + 1])
        dx = (jj + j0 - SIZE / 2 + 0.5) * RES + self.origin[0] - pose[0]
        dy = (ii + i0 - SIZE / 2 + 0.5) * RES + self.origin[1] - pose[1]
        co, si = math.cos(pose[2]), math.sin(pose[2])
        return dx * co + dy * si, -dx * si + dy * co

    def route_known(self, pose, goal, soft=True):
        """Way home: the cheapest route where cells the robot has driven cost DRIVEN_COST and floor it only saw costs
        NEW_COST - the way it knows works, not the shortest (getting home matters, not the time). Waypoints every ~0.3 m
        along it (no corner cutting across new floor). None if the map has no way there."""
        start, g = self.cell(*pose[:2]), self.cell(*goal)
        if start is None or g is None or not (0 < start[0] < SIZE - 1 and 0 < start[1] < SIZE - 1):
            return None
        walls = self.nav_walls() if soft else self.walls()
        blocked = cv2.dilate(walls.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * INFLATE + 1,) * 2)) > 0
        si, sj = start
        near = (slice(max(0, si - 3), si + 4), slice(max(0, sj - 3), sj + 4))
        blocked[near] = self.walls()[near]
        ok = (self.free | self.visited) & ~blocked
        ok[start] = True
        ok[0, :] = ok[-1, :] = ok[:, 0] = ok[:, -1] = False
        if not ok[g]:  # goal itself too close to something now: nearest open cell within 0.5 m
            ii, jj = np.nonzero(ok[max(0, g[0] - 5):g[0] + 6, max(0, g[1] - 5):g[1] + 6])
            if not len(ii):
                return None
            k = np.argmin((ii - min(5, g[0])) ** 2 + (jj - min(5, g[1])) ** 2)
            g = (max(0, g[0] - 5) + int(ii[k]), max(0, g[1] - 5) + int(jj[k]))
        okf, costf = ok.ravel().tolist(), np.where(self.visited, DRIVEN_COST, NEW_COST).ravel().tolist()
        s0, gf = si * SIZE + sj, g[0] * SIZE + g[1]
        gi, gj = g
        h = lambda c: (lambda di, dj: DRIVEN_COST * (max(di, dj) + 0.414 * min(di, dj)))(abs(c // SIZE - gi), abs(c % SIZE - gj))
        best, par, q = {s0: 0.0}, {s0: -1}, [(h(s0), 0.0, s0)]  # A*: octile distance x the cheapest cell, never too high
        steps = [(d, 1.0) for d in (1, -1, SIZE, -SIZE)] + [(d, 1.414) for d in (SIZE + 1, SIZE - 1, -SIZE + 1, -SIZE - 1)]
        while q:
            _, c0, c = heapq.heappop(q)
            if c == gf:
                break
            if c0 > best[c]:
                continue
            for d, f in steps:
                n = c + d
                if okf[n]:
                    nc = c0 + f * costf[n]
                    if nc < best.get(n, math.inf):
                        best[n], par[n] = nc, c
                        heapq.heappush(q, (nc + h(n), nc, n))
        if gf not in par:  # padded legs closed every way: they are soft, plan on the plain walls
            return self.route_known(pose, goal, soft=False) if soft else None
        cells = [gf]
        while par[cells[-1]] >= 0:
            cells.append(par[cells[-1]])
        cells = cells[::-1][1:]
        return [self.xy(divmod(c, SIZE)) for c in cells[2::3]] + [self.xy(g)] if cells else [self.xy(g)]

    def mark_ahead(self, pose, d=0.25):
        """Bump / cliff: mark the spot in front of the robot as blocked."""
        x, y, th = pose
        c = self.cell(x + d * math.cos(th), y + d * math.sin(th))
        if c:
            self.bumps[max(0, c[0] - 1):c[0] + 2, max(0, c[1] - 1):c[1] + 2] = True

    def clear(self, p, q, r=2, w=None):
        """True if the straight line p -> q (odom x, y) has no obstacle within r cells (robot width).
        w: walls() if the caller already has it (it costs a full-grid pass)."""
        w = self.nav_walls() if w is None else w
        n = int(math.hypot(q[0] - p[0], q[1] - p[1]) / (RES / 2)) + 1
        for t in np.linspace(0, 1, n):
            c = self.cell(p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))
            if c and w[max(0, c[0] - r):c[0] + r + 1, max(0, c[1] - r):c[1] + r + 1].any():
                return False
        return True

    def _view(self, x, y, angles, rng, walls):
        """Cells visible from (x, y) along the given ray angles out to rng, each ray stopping at the first wall."""
        t = np.arange(0, rng, RES / 2)
        i = ((y + np.sin(angles)[:, None] * t - self.origin[1]) / RES + SIZE / 2).astype(int)
        j = ((x + np.cos(angles)[:, None] * t - self.origin[0]) / RES + SIZE / 2).astype(int)
        inb = (i >= 0) & (i < SIZE) & (j >= 0) & (j < SIZE)
        i, j = np.where(inb, i, 0), np.where(inb, j, 0)
        ok = np.cumsum(walls[i, j] | ~inb, axis=1) == 0
        return i[ok], j[ok]

    def see(self, pose, hfov, rng=SEE_RANGE, rays=21):
        """Mark the floor the camera covers from pose as checked: its field of view out to rng, stopping at walls."""
        if self.origin is not None:
            x, y, th = pose
            self.seen[self._view(x, y, th + np.linspace(-hfov / 2, hfov / 2, rays), rng, self.walls())] = True

    def moved(self, old, new):
        """The odom frame changed (Create3 restarted, or drift fixed when it docked again): the dock was at pose old
        and is at pose new now. Moves every layer so the map lines up again. Returns f(x, y) for points (crumbs, spots)."""
        self._nav = (None, None)  # cached driving walls are in the old frame
        d = new[2] - old[2]
        cd, sd = math.cos(d), math.sin(d)
        f = lambda x, y: (new[0] + cd * (x - old[0]) - sd * (y - old[1]), new[1] + sd * (x - old[0]) + cd * (y - old[1]))
        if self.origin is None or (abs(d) < 0.02 and math.dist(old[:2], new[:2]) < 0.03):
            return f  # too small to move cells: the map still fits within a cell
        c = SIZE / 2 - 0.5
        P = np.array([[RES, 0, self.origin[0] - c * RES], [0, RES, self.origin[1] - c * RES], [0, 0, 1]])  # cell -> odom
        back = np.array([[cd, sd, 0], [-sd, cd, 0], [0, 0, 1]]) @ np.array([[1, 0, -new[0]], [0, 1, -new[1]], [0, 0, 1]])
        back = np.array([[1, 0, old[0]], [0, 1, old[1]], [0, 0, 1]]) @ back  # new odom -> old odom
        M = (np.linalg.inv(P) @ back @ P)[:2]  # new cell -> old cell (cols = x, rows = y)
        F = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]  # old cell -> new cell
        for k, v in vars(self).items():
            if isinstance(v, np.ndarray):
                w = cv2.warpAffine(v.astype(np.float32), M, (SIZE, SIZE), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
                w = w.astype(v.dtype)
                # the backward warp can skip single cells (chair legs) when turned: also push every set cell forward
                i, j = np.nonzero(v)
                c = np.rint(F @ np.vstack([j, i, np.ones_like(i)])).astype(int)  # rows: new col, new row
                ok = (c[0] >= 0) & (c[0] < SIZE) & (c[1] >= 0) & (c[1] < SIZE)
                np.maximum.at(w, (c[1][ok], c[0][ok]), v[i[ok], j[ok]])
                setattr(self, k, w)
        return f

    def xy(self, c):
        """Cell (row, col) -> odom (x, y) of its centre."""
        return self.origin[0] + (c[1] - SIZE / 2 + 0.5) * RES, self.origin[1] + (c[0] - SIZE / 2 + 0.5) * RES

    def on_edge(self, pose):
        """Robot off the grid or on its outer row/column: planners can't run from there."""
        c = self.cell(pose[0], pose[1])
        return c is None or not (0 < c[0] < SIZE - 1 and 0 < c[1] < SIZE - 1)

    def _reach(self, pose, goal=None):
        """Breadth-first search from the robot over driveable cells (INFLATE from walls, never unknown):
        (driving distance in cells, parent, walls); grids are None if the robot is off the map.
        goal (cell): stop as soon as it is reached (re-routing to a known goal)."""
        if self.on_edge(pose):  # grid edge: neighbours would wrap
            return None, None, None
        start = self.cell(pose[0], pose[1])
        walls = self.nav_walls()
        blocked = cv2.dilate(walls.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * INFLATE + 1,) * 2)) > 0
        si, sj = start
        near = (slice(max(0, si - 3), si + 4), slice(max(0, sj - 3), sj + 4))
        blocked[near] = self.walls()[near]  # it may sit closer to a wall than INFLATE (on the dock), or in a leg's pad: let it out
        ok = (self.free | self.visited) & ~blocked
        ok[start] = True
        ok[0, :] = ok[-1, :] = ok[:, 0] = ok[:, -1] = False  # grid edge: flat neighbours below can't wrap rows
        # plain lists on flat indices: ~10x faster than numpy element access (this runs while holding the lock)
        okf, distf, par = ok.ravel().tolist(), [-1] * (SIZE * SIZE), [-1] * (SIZE * SIZE)
        s0, g = si * SIZE + sj, (goal[0] * SIZE + goal[1] if goal else -1)
        distf[s0], q = 0, deque([s0])
        while q:
            c = q.popleft()
            if c == g:
                break
            d = distf[c] + 1
            for n in (c + 1, c - 1, c + SIZE, c - SIZE):
                if okf[n] and distf[n] < 0:
                    distf[n], par[n] = d, c
                    q.append(n)
        return np.array(distf, np.int32).reshape(SIZE, SIZE), np.array(par, np.int32).reshape(SIZE, SIZE), walls

    def _corners(self, pose, parent, g, walls):
        """Waypoints from the robot to cell g along the BFS parents, cut down to the corners (straight legs that stay
        clear of walls)."""
        cells = [g]
        while parent[cells[-1]] >= 0:
            cells.append(divmod(int(parent[cells[-1]]), SIZE))
        pts = [self.xy(c) for c in cells[::-1][1:]] or [self.xy(g)]
        out, cur = [], (pose[0], pose[1])
        for m in range(1, len(pts)):
            if not self.clear(cur, pts[m], INFLATE, walls):
                out.append(pts[m - 1])
                cur = pts[m - 1]
        return out + [pts[-1]]

    def route_to(self, pose, goal):
        """Fresh waypoints to goal (x, y) on the current map, or None if it can't be reached any more.
        Used while driving: walls that appeared (or people who left) change the way."""
        g = self.cell(*goal)
        if g is None:
            return None
        dist, parent, walls = self._reach(pose, g)
        if dist is None:
            return None
        if dist[g] < 0:  # goal itself now too close to something: nearest reachable cell within 0.5 m of it
            win = dist[max(0, g[0] - 5):g[0] + 6, max(0, g[1] - 5):g[1] + 6]
            ii, jj = np.nonzero(win >= 0)
            if not len(ii):
                return None
            k = np.argmin((ii - min(5, g[0])) ** 2 + (jj - min(5, g[1])) ** 2)
            g = (max(0, g[0] - 5) + int(ii[k]), max(0, g[1] - 5) + int(jj[k]))
        return self._corners(pose, parent, g, walls)

    def route_near(self, pose, goal):
        """Waypoints to the reachable cell nearest goal (x, y), for goals in unknown space (a person behind a box the
        LiDAR hasn't seen round yet): driving there shows what is behind, and the next plan gets closer. None if
        nothing is reachable."""
        g = self.cell(*goal)
        dist, parent, walls = self._reach(pose)
        if dist is None or g is None:
            return None
        ii, jj = np.nonzero(dist >= 0)
        if not len(ii):
            return None
        k = np.argmin((ii - g[0]) ** 2 + (jj - g[1]) ** 2 + 0.05 * dist[ii, jj] ** 2)
        return self._corners(pose, parent, (int(ii[k]), int(jj[k])), walls)

    def path_clear(self, pose, path):
        """True while the remaining path doesn't run into anything on the map (robot width, no extra margin)."""
        w, pts = self.nav_walls(), [tuple(pose[:2])] + list(path)
        return all(self.clear(a, b, 1, w) for a, b in zip(pts, pts[1:]))

    def gain_at(self, xy, walls=None):
        """m2 of floor the camera hasn't checked that a look-around at xy would see."""
        w = self.walls() if walls is None else walls
        unchecked = self.free & ~self.seen & ~w
        rays = np.linspace(0, 2 * math.pi, 90, endpoint=False)
        return float(np.count_nonzero(unchecked[self._view(*xy, rays, SEE_RANGE, w)])) * RES * RES

    def plan(self, pose, cost=1.0, min_d=0.5, n_cand=25, banned=()):
        """Next place to look from: the reachable spot where a 360 look-around would check the most new floor,
        minus `cost` per metre of driving there; within MAX_GO m of driving if anything worth it is there.
        Returns (waypoints [(x, y)], gain m2, goal (x, y)); waypoints None = nothing left worth looking at (or
        nothing reachable). banned: goals that failed recently, nothing within 0.5 m of them is picked.
        A quick square count of unchecked floor picks n_cand spread-out candidates; each is then scored with the same
        wall-stopped rays the camera uses (see()), so it never picks a spot that would only 'see' through a wall.
        shortcut: the best spot may be outside the n_cand candidates late in a search; raise n_cand if it stops early."""
        dist, parent, walls = self._reach(pose)
        if dist is None:
            return None, 0.0, None
        k = 2 * int(SEE_RANGE / RES) + 1
        nav, walls = walls, self.walls()  # padded legs are for driving; the camera sees past them
        unchecked = (self.free & ~self.seen & ~walls).astype(np.float32)
        gain = cv2.boxFilter(unchecked, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT) * RES * RES
        ok = dist >= min_d / RES
        for bx, by in banned:
            b = self.cell(bx, by)
            if b:
                ok[max(0, b[0] - 5):b[0] + 6, max(0, b[1] - 5):b[1] + 6] = False
        rays = np.linspace(0, 2 * math.pi, 90, endpoint=False)
        best, g = (-math.inf, 0.0), None
        for limit in (MAX_GO / RES, math.inf):  # near first; far only when nothing near is worth a look
            rough = np.where(ok & (dist <= limit), gain - cost * dist * RES, -np.inf)
            cands = []
            for f in np.argsort(-rough, axis=None)[:4000]:
                c = divmod(int(f), SIZE)
                if not np.isfinite(rough[c]) or len(cands) == n_cand:
                    break
                if all(abs(c[0] - d[0]) + abs(c[1] - d[1]) >= 5 for d in cands):  # spread out: 50 cm apart
                    cands.append(c)
            for c in cands:
                real = float(np.count_nonzero(unchecked[self._view(*self.xy(c), rays, SEE_RANGE, walls)])) * RES * RES
                if real >= DONE_GAIN and real - cost * dist[c] * RES > best[0]:
                    best, g = (real - cost * dist[c] * RES, real), c
            if g is not None:
                break
        if g is None:
            return None, 0.0, None
        return self._corners(pose, parent, g, nav), best[1], self.xy(g)

    def colours(self):
        """Grid as BGR: dark = unknown, grey = floor (LiDAR), green = checked by the camera, blue = driven,
        white = fixed obstacle (remembered), orange = something there now that hasn't stayed (a person walking by)."""
        img = np.full((SIZE, SIZE, 3), 35, np.uint8)
        img[self.free] = (55, 55, 55)
        img[self.seen] = (50, 105, 45)
        img[self.visited] = (110, 70, 30)
        img[self.hits >= 2] = (0, 140, 255)
        img[self.static | self.bumps] = (235, 235, 235)
        return img

    def image(self, pose, trail=(), route=()):
        """BGR picture of the 8 x 8 m around the robot (colours()), yellow = breadcrumbs, green line = path."""
        x, y, th = pose
        i, j = self.cell(x, y) or (SIZE // 2, SIZE // 2)
        img = self.colours()
        i0, j0 = min(max(i - VIEW // 2, 0), SIZE - VIEW), min(max(j - VIEW // 2, 0), SIZE - VIEW)
        big = cv2.resize(img[i0:i0 + VIEW, j0:j0 + VIEW][::-1], (VIEW * SCALE, VIEW * SCALE),
                         interpolation=cv2.INTER_NEAREST)
        px, py = (j - j0) * SCALE + 1, (VIEW - 1 - (i - i0)) * SCALE + 1  # rows flipped so +y is up

        def to_px(p):  # odom point -> pixel in this window
            pi, pj = (p[1] - self.origin[1]) / RES + SIZE / 2, (p[0] - self.origin[0]) / RES + SIZE / 2
            return int((pj - j0) * SCALE + 1), int((VIEW - (pi - i0)) * SCALE + 1)
        for p in trail:
            cv2.circle(big, to_px(p), SCALE // 2, (0, 220, 255), -1)
        pts = [(px, py)] + [to_px(p) for p in route]
        for a, b in zip(pts, pts[1:]):
            cv2.line(big, a, b, (0, 255, 0), SCALE // 3 + 1)
        cv2.circle(big, (px, py), 2 * SCALE, (0, 0, 255), -1)  # robot: 20 cm radius
        cv2.line(big, (px, py), (int(px + 5 * SCALE * math.cos(th)), int(py - 5 * SCALE * math.sin(th))), (0, 0, 255), SCALE // 3 + 1)
        return big


    def image_up(self, pose, trail=(), route=(), pts=None, gaps=(), px=500, span=6.0, back=0.5):
        """Driving map: robot pointing up, span x span m at px x px; back = part of the map behind the robot (0.5 =
        robot in the centre). pts = live LiDAR points and gaps = too-narrow openings [((fwd, left), (fwd, left))],
        both in the robot frame (m)."""
        x, y, th = pose
        s, c, sn, h = px / span, math.cos(th), math.sin(th), px / 2
        hy = px * (1 - back)  # robot row

        def scr(fwd, left):  # robot frame -> pixel
            return int(h - left * s), int(hy - fwd * s)

        def to_px(p):  # odom -> pixel
            dx, dy = p[0] - x, p[1] - y
            return scr(c * dx + sn * dy, -sn * dx + c * dy)
        img = self.colours()
        # grid cell (col j, row i) -> pixel: the same rotation as scr(), written as one affine warp
        cx0 = self.origin[0] - x + (0.5 - SIZE / 2) * RES
        cy0 = self.origin[1] - y + (0.5 - SIZE / 2) * RES
        M = np.float32([[s * sn * RES, -s * c * RES, h + s * sn * cx0 - s * c * cy0],
                        [-s * c * RES, -s * sn * RES, hy - s * c * cx0 - s * sn * cy0]])
        big = cv2.warpAffine(img, M, (px, px), flags=cv2.INTER_NEAREST, borderValue=(35, 35, 35))
        for r in (0.5, 1, 2):  # 0.5 / 1 / 2 m rings for scale
            cv2.circle(big, (int(h), int(hy)), int(r * s), (70, 70, 70), 1)
        for p in trail:
            cv2.circle(big, to_px(p), 3, (0, 220, 255), -1)
        line = [(int(h), int(hy))] + [to_px(p) for p in route]
        for a, b in zip(line, line[1:]):
            cv2.line(big, a, b, (0, 255, 0), 2)
        if pts is not None:
            for p in zip(*pts):
                cv2.circle(big, scr(*p), 2, (0, 140, 255), -1)
        for p, q in gaps:
            a, b = scr(*p), scr(*q)
            cv2.line(big, a, b, (0, 0, 255), 3)
            cv2.putText(big, f'{math.dist(p, q) * 100:.0f} cm', ((a[0] + b[0]) // 2 + 4, (a[1] + b[1]) // 2 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 80, 255), 1)
        return big  # no robot drawn: the page puts the robot sticker (robot.svg) and the IR sensors on top


def shift(v, di, dj, fill=0):
    """Grid moved by (di, dj) cells: new[i, j] = old[i + di, j + dj], fill where nothing was."""
    out = np.full_like(v, fill)
    n = v.shape[0]
    if abs(di) < n and abs(dj) < n:
        out[max(0, -di):n - max(0, di), max(0, -dj):n - max(0, dj)] = v[max(0, di):n - max(0, -di), max(0, dj):n - max(0, -dj)]
    return out


def scan_points(ranges, angle_min, inc, lidar_yaw, lidar_x, max_r=8.0):
    """LiDAR returns in the robot frame: (fwd array, left array), metres."""
    r = np.asarray(ranges, float)
    a = angle_min + inc * np.arange(len(r)) + lidar_yaw
    ok = np.isfinite(r) & (r > 0.15) & (r < max_r)
    return r[ok] * np.cos(a[ok]) + lidar_x, r[ok] * np.sin(a[ok])


def free_ahead(fwd, left, bearing, half_w):
    """Free distance from the robot's front edge along `bearing` (rad, robot frame) in a corridor 2*half_w wide,
    from LiDAR points (scan_points). inf if nothing is in the way."""
    c, s = math.cos(bearing), math.sin(bearing)
    f, l = fwd * c + left * s, left * c - fwd * s
    m = (f > 0) & (np.abs(l) < half_w)
    return float(f[m].min()) - 0.17 if m.any() else math.inf  # 0.17 m: Create3 radius


def steer(fwd, left, want, need, half_w, prefer=None, step=math.radians(10), max_off=math.radians(120)):
    """Local obstacle avoidance on the live LiDAR: an open direction (at least `need` m free in a robot-wide corridor)
    close to `want` (rad, robot frame). prefer = last tick's choice (robot frame): directions near it cost less, so it
    commits to one side of an obstacle instead of flipping left/right every tick when both look the same.
    None if nothing within max_off of want is open.
    The planned path knows the map; this handles what the map doesn't have yet (people, chair legs, a door that
    closed) and smooths the corners, without stopping to re-plan."""
    offs = [k * step for k in range(-int(max_off / step), int(max_off / step) + 1)]
    cost = lambda o: abs(o) + (0.5 * abs(angle_diff(want + o, prefer)) if prefer is not None else 0.0)
    for o in sorted(offs, key=cost):
        b = angle_diff(want + o, 0.0)
        if free_ahead(fwd, left, b, half_w) >= need:
            return b
    return None


def narrow_gaps(ranges, angle_min, inc, lidar_yaw, lidar_x, width, max_r=2.0, deeper=0.3, min_w=0.2):
    """Openings the robot can't fit through: [((fwd, left), (fwd, left))] in the robot frame.
    An opening = the LiDAR sees past two edges: every beam between them goes at least `deeper` m further than
    both edges (or gets no return). Its width = distance between the two edge points; kept if under `width`.
    Slots under min_w (gaps inside one piece of furniture, clutter) are left out: nobody tries those.
    shortcut: width is measured edge to edge, not the true narrowest point; fine for poles, legs, door frames."""
    r = [float(v) for v in ranges]  # plain floats: this loop is ~25x faster than on numpy scalars
    n = len(r)
    ok = lambda v: 0.15 < v < max_r  # NaN compares False
    far = lambda v, lim: v == math.inf or (v > lim and v < math.inf)
    out = []
    for i in range(n):
        if not ok(r[i]):
            continue
        lim = r[i] + deeper
        k = (i + 1) % n
        if not far(r[k], lim):
            continue  # not an edge: the next beam doesn't go past this one
        for _ in range(n // 4):  # look up to 90 deg on for the other edge
            if not far(r[k], lim):
                break
            k = (k + 1) % n
        else:
            continue
        j = k
        if not ok(r[j]) or not all(far(r[(i + m) % n], r[j] + deeper) for m in range(1, (j - i) % n)):
            continue  # far side is no object in range, or a slanted surface rather than a second object
        ai, aj = angle_min + inc * i + lidar_yaw, angle_min + inc * j + lidar_yaw
        p = (r[i] * math.cos(ai) + lidar_x, r[i] * math.sin(ai))
        q = (r[j] * math.cos(aj) + lidar_x, r[j] * math.sin(aj))
        if min_w < math.dist(p, q) < width:
            out.append((p, q))
    return out


class Trail:
    """Breadcrumbs from the undock point: one every STEP m driven."""
    STEP, DOCK_GAP, REACH = 0.3, 0.6, 4.0

    def __init__(self, start=None):
        self.pts = [start] if start else []

    def add(self, x, y, clear=None):
        """New crumb every STEP m. Back near an older crumb (drove a loop / came back): cut the loop, so the trail
        stays the shortest crumb path to the dock (at 30, back near 12 -> trail is 0..12). clear(p, q) -> bool
        stops a cut through a thin wall."""
        if self.pts and math.hypot(x - self.pts[-1][0], y - self.pts[-1][1]) < self.STEP:
            return
        k = next((k for k, p in enumerate(self.pts[:-1]) if math.hypot(x - p[0], y - p[1]) < self.STEP
                  and (clear is None or clear(p, (x, y)))), None)
        if k is None:
            self.pts.append((x, y))
        else:
            self.pts = self.pts[:k + 1]  # new list, not in-place: the web threads read pts while drawing

    def route(self, x, y, clear):
        """Way back from (x, y): from each point jump to the crumb nearest the start that has a clear straight
        line (clear(p, q) -> bool), so loops and detours are cut. Stops DOCK_GAP m short of the start (the dock),
        where the Create3 Dock action takes over."""
        s = self.pts[0]
        pts = [p for p in self.pts[::-1] if math.hypot(p[0] - s[0], p[1] - s[1]) >= self.DOCK_GAP]
        out, cur, i = [], (x, y), 0
        while i < len(pts):
            near = [k for k in range(len(pts) - 1, i - 1, -1)
                    if math.hypot(pts[k][0] - cur[0], pts[k][1] - cur[1]) <= self.REACH]
            j = next((k for k in near if clear(cur, pts[k])), i)  # none clear: just take the next crumb
            out.append(pts[j])
            cur, i = pts[j], j + 1
        return out


def angle_diff(a, b):
    """a - b wrapped to -pi..pi."""
    return (a - b + math.pi) % (2 * math.pi) - math.pi

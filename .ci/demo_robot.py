"""Placeholder robot for viewing the web UI on the PC: drivable base (/cmd_vel -> /odom), a furnished 6x6 m room
for the LiDAR, IR sensors from the same room, a drawn camera view with an orange ball, battery, dock actions, and a person walking a slow loop (for Follow
person) with fake OAK-D neural-net detections of the person and the ball."""
import math, os, time, threading
import numpy as np, cv2, rclpy
from rclpy.node import Node
from rclpy.action import ActionServer
from rclpy.executors import SingleThreadedExecutor
from geometry_msgs.msg import TwistStamped, TransformStamped
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan, BatteryState
from std_srvs.srv import Empty
from irobot_create_msgs.action import Undock, Dock
from irobot_create_msgs.msg import DockStatus, IrIntensityVector, IrIntensity, IrOpcode
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose

W = 3.0  # room -3..3 m; a table, a box, a doorway 30 cm wide (too narrow: red line) and a wide one
SEGS = [((-W, -W), (W, -W)), ((W, -W), (W, W)), ((W, W), (-W, W)), ((-W, W), (-W, -W)),
        ((1.0, -1.6), (1.6, -1.6)), ((1.6, -1.6), (1.6, -1.0)), ((1.6, -1.0), (1.0, -1.0)), ((1.0, -1.0), (1.0, -1.6)),
        ((-3.0, 1.5), (-1.3, 1.5)), ((-1.0, 1.5), (0.2, 1.5)), ((0.9, 1.5), (3.0, 1.5)),
        ((-1.8, -1.2), (-1.4, -1.2)), ((-1.4, -1.2), (-1.4, -2.0)),
        ((-0.2, -0.13), (-0.2, 0.13)), ((-0.2, 0.13), (-0.34, 0.13)), ((-0.34, 0.13), (-0.34, -0.13)), ((-0.34, -0.13), (-0.2, -0.13))]
DOCK, NDOCK = (-0.2, 0.0), 4  # charging dock: front face at x = -0.2, IR beam pointing +x; docked robot at (0, 0) facing it
BALL, BALL_R, BALL_Z = (1.2, 0.0), 0.08, 0.244  # orange ball on a stool, at camera height, right in front at start:
# it fills the green calibration square; the LiDAR sees it too (octagon below)
SEGS += [((BALL[0] + BALL_R * math.cos(k * math.pi / 4), BALL[1] + BALL_R * math.sin(k * math.pi / 4)),
          (BALL[0] + BALL_R * math.cos((k + 1) * math.pi / 4), BALL[1] + BALL_R * math.sin((k + 1) * math.pi / 4))) for k in range(8)]
TALL = {0, 1, 2, 3, 8, 9, 10}  # room walls + the wall with the doorways go above the picture; furniture is 45 cm
COLS = [(170, 175, 180)] * 4 + [(60, 90, 140)] * 4 + [(165, 170, 175)] * 3 + [(40, 60, 90)] * 2 + [(35, 35, 35)] * 4 + [(0, 120, 255)] * 8
IR_A = 10.9  # IR value = IR_A / (d + 0.02)^2, d = m from the bumper: ~150 at 25 cm, ~900 at 9 cm, ~1700 at 6 cm
IR = {'side_left': 1.14, 'left': 0.66, 'front_left': 0.35, 'front_center_left': 0.05,
      'front_center_right': -0.24, 'front_right': -0.59, 'right': -1.14}


def cast(x, y, angles, which=False, segs=None):
    a = np.asarray(SEGS if segs is None else segs, float); p, q = a[:, 0], a[:, 1]
    dx, dy = np.cos(angles)[:, None], np.sin(angles)[:, None]
    ex, ey = (q - p)[:, 0][None], (q - p)[:, 1][None]
    den = dx * ey - dy * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        t = ((p[:, 0][None] - x) * ey - (p[:, 1][None] - y) * ex) / den
        u = ((p[:, 0][None] - x) * dy - (p[:, 1][None] - y) * dx) / den
    t = np.where((np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1), t, np.inf)
    return (t.min(axis=1), t.argmin(axis=1)) if which else t.min(axis=1)


PERSON_R, PERSON_H = 0.18, 1.7  # m: walking person, seen by the LiDAR as a 36 cm circle (legs + body)


def person_at(t):
    """A slow loop through the room, one lap in 100 s (~0.1 m/s)."""
    ph = (t % 100.0) / 100.0 * 2 * math.pi  # open floor of the lower room: clear of the doorway wall, box, dock, ball
    return 0.2 + 2.0 * math.cos(ph), 0.15 + 0.85 * math.sin(ph)


def ray_circle(x, y, angles, cx, cy, r):
    dx, dy = np.cos(angles), np.sin(angles)
    b = dx * (cx - x) + dy * (cy - y)
    c = (cx - x) ** 2 + (cy - y) ** 2 - r * r
    disc = b * b - c
    t = b - np.sqrt(np.maximum(disc, 0))
    return np.where((disc > 0) & (t > 0), t, np.inf)


class Demo(Node):
    def __init__(s):
        super().__init__('demo_base')
        s.x, s.y, s.th, s.v, s.w, s.cmd_t, s.docked, s.pct = 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, False, 0.74
        s.ry, s.rx = np.mgrid[0:250, 0:250]
        s.vig = (1 - 0.35 * (((s.rx - 125) / 125) ** 2 + ((s.ry - 125) / 125) ** 2) / 2)[..., None]  # lens vignette
        s.create_subscription(TwistStamped, '/cmd_vel', s.on_cmd, 10)
        # tf like the real robot (SLAM on the PC needs it: pc/slam.sh sim). DEMO_DRIFT=1: wheels 2 % / turns 3 % off,
        # so odometry drifts from the truth as on the robot and SLAM has something to correct
        s.drift = (1.02, 1.03) if os.environ.get('DEMO_DRIFT') == '1' else (1.0, 1.0)
        s.ox, s.oy, s.oth = s.x, s.y, s.th  # what the wheels say
        s.tf = TransformBroadcaster(s)
        s.tfs = StaticTransformBroadcaster(s)
        t = TransformStamped(); t.header.frame_id, t.child_frame_id = 'base_link', 'rplidar_link'
        t.transform.translation.z = 0.193; t.transform.rotation.z, t.transform.rotation.w = math.sin(math.pi / 4), math.cos(math.pi / 4)
        s.tfs.sendTransform(t)
        s.odom = s.create_publisher(Odometry, '/odom', 10); s.scan = s.create_publisher(LaserScan, '/scan', 10)
        s.dock = s.create_publisher(DockStatus, '/dock_status', 10); s.bat = s.create_publisher(BatteryState, '/battery_state', 10)
        s.img = s.create_publisher(Image, '/oakd/rgb/preview/image_raw', 10)
        s.ir = s.create_publisher(IrIntensityVector, '/ir_intensity', 10)
        s.op = s.create_publisher(IrOpcode, '/ir_opcode', 10); s.vis = False
        s.dets = s.create_publisher(Detection2DArray, '/oakd/nn/detections', 10)
        s.create_service(Empty, '/start_motor', lambda q, r: r); s.create_service(Empty, '/stop_motor', lambda q, r: r)
        s.g = Node('demo_actions'); ActionServer(s.g, Undock, '/undock', s.undock); ActionServer(s.g, Dock, '/dock', s.do_dock)
        s.t = s.t0 = time.monotonic()  # s.t: odometry tick; s.t0: start (walking person)
        for dt, f in ((0.05, s.pub_odom), (0.125, s.pub_scan), (0.2, s.pub_dock), (1.0, s.pub_bat), (0.066, s.pub_img), (0.017, s.pub_ir), (0.1, s.pub_beacon)):
            s.create_timer(dt, f)

    def on_cmd(s, m):
        s.v, s.w, s.cmd_t = m.twist.linear.x, m.twist.angular.z, time.monotonic()

    def pub_odom(s):
        now = time.monotonic(); dt, s.t = now - s.t, now
        if now - s.cmd_t > 0.5: s.v = s.w = 0.0
        if not s.docked:
            s.th += s.w * dt
            nx, ny = s.x + s.v * dt * math.cos(s.th), s.y + s.v * dt * math.sin(s.th)
            s.oth += s.w * dt * s.drift[1]
            if cast(nx, ny, np.linspace(0, 2 * math.pi, 36, endpoint=False)).min() > 0.18:
                s.x, s.y = nx, ny
                s.ox, s.oy = s.ox + s.v * dt * s.drift[0] * math.cos(s.oth), s.oy + s.v * dt * s.drift[0] * math.sin(s.oth)
        m = Odometry(); m.header.stamp = s.get_clock().now().to_msg(); m.header.frame_id, m.child_frame_id = 'odom', 'base_link'
        m.pose.pose.position.x, m.pose.pose.position.y = s.ox, s.oy
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(s.oth / 2), math.cos(s.oth / 2); s.odom.publish(m)
        t = TransformStamped(); t.header, t.child_frame_id = m.header, 'base_link'
        t.transform.translation.x, t.transform.translation.y = s.ox, s.oy
        t.transform.rotation = m.pose.pose.orientation; s.tf.sendTransform(t)

    def teleport(s, x, y, th):
        """Dock / undock moves: the wheels' odometry moves the same way (in the robot's own frame)."""
        dx, dy = x - s.x, y - s.y
        fx, fy = math.cos(s.th) * dx + math.sin(s.th) * dy, -math.sin(s.th) * dx + math.cos(s.th) * dy
        s.ox, s.oy = s.ox + math.cos(s.oth) * fx - math.sin(s.oth) * fy, s.oy + math.sin(s.oth) * fx + math.cos(s.oth) * fy
        s.oth += th - s.th
        s.x, s.y, s.th = x, y, th

    def pub_scan(s):
        m = LaserScan(); m.header.stamp = s.get_clock().now().to_msg(); m.header.frame_id = 'rplidar_link'; n = 720
        m.angle_min, m.angle_increment, m.range_min, m.range_max = -math.pi, 2 * math.pi / n, 0.15, 12.0
        m.angle_max = m.angle_min + m.angle_increment * (n - 1)  # SLAM checks the reading count against it
        a = m.angle_min + m.angle_increment * np.arange(n) + math.pi / 2 + s.th  # LiDAR turned 90 deg like the real one
        r = np.minimum(cast(s.x, s.y, a), ray_circle(s.x, s.y, a, *person_at(time.monotonic() - s.t0), PERSON_R))
        r = r + np.random.normal(0, 0.005, n)
        m.ranges = r.astype(np.float32).tolist(); s.scan.publish(m)

    def pub_ir(s):
        """7 IR sensors on the bumper (r 0.171 m), each a ~20 deg cone, 59 msgs/s like the Create3."""
        m = IrIntensityVector()
        for k, b in IR.items():
            a = s.th + b + np.radians([-10, -5, 0, 5, 10])
            d = float(cast(s.x, s.y, a).min()) - 0.171
            v = IR_A / (max(d, 0.0) + 0.02) ** 2 if d < 0.35 else 0
            m.readings.append(IrIntensity(header=m.header.__class__(frame_id='ir_intensity_' + k),
                                          value=int(min(3500, v * np.random.uniform(0.95, 1.05)) + np.random.randint(0, 8))))
        s.ir.publish(m)

    def beam(s):
        """Dock IR as the robot hears it: (code or None, front receiver hears it, distance). Beam +-60 deg, 2.5 m,
        blocked by walls/furniture; red buoy right half, green left half, both near the centre line; force field
        (+1, or 161 alone) within 0.6 m."""
        rx, ry = s.x - DOCK[0], s.y - DOCK[1]
        d, a = math.hypot(rx, ry), math.atan2(ry, rx)
        if s.docked or d > 2.5 or abs(a) > math.pi / 2:
            return None, False, d
        to = math.atan2(-ry, -rx)
        if float(cast(s.x, s.y, np.array([to]), segs=SEGS[:-8 - NDOCK] + SEGS[-8:])[0]) < d - 0.05:
            return None, False, d  # something between the robot and the dock
        ff = d < 0.6
        if abs(a) > math.radians(60):
            return (IrOpcode.CODE_IR_FORCE_FIELD if ff else None), False, d
        red, green = a < math.radians(12), a > -math.radians(12)
        code = IrOpcode.CODE_IR_BUOY_BOTH if red and green else IrOpcode.CODE_IR_BUOY_RED if red else IrOpcode.CODE_IR_BUOY_GREEN
        front = abs(math.atan2(math.sin(to - s.th), math.cos(to - s.th))) < math.radians(12)
        return code + ff, front, d

    def pub_beacon(s):
        code, front, d = s.beam()
        s.vis = bool(code) and front and d < 1.2
        if code:
            s.op.publish(IrOpcode(opcode=code, sensor=IrOpcode.SENSOR_OMNI))
            if front:
                s.op.publish(IrOpcode(opcode=code, sensor=IrOpcode.SENSOR_DIRECTIONAL_FRONT))

    def pub_dock(s):
        s.dock.publish(DockStatus(is_docked=s.docked, dock_visible=s.vis))

    def pub_bat(s):
        s.pct = min(1.0, s.pct + 0.0005) if s.docked else max(0.05, s.pct - 0.0001)
        cur = 1.6 if s.docked else -1.1 - 0.4 * (abs(s.v) > 0)
        v = 13.2 + 3.3 * s.pct + 0.15 * cur  # 4 cells, ~3.3-4.1 V each, sags under load
        m = BatteryState(percentage=s.pct, voltage=v, current=cur, charge=1.62 * s.pct, capacity=1.62,
                         design_capacity=float('nan'), temperature=31.0, power_supply_health=1); s.bat.publish(m)

    def pub_img(s):
        """Ray-cast camera (same room as the LiDAR): one ray per column, walls/furniture shaded by distance, floor,
        the ball as a shaded sphere on a stool. Level camera 24.4 cm up, 42 deg wide, like the OAK-D preview."""
        hfov = 2 * math.atan(math.tan(math.radians(69) / 2) * 9 / 16)
        f = 125 / math.tan(hfov / 2)
        rel = np.arctan((125 - np.arange(250) + 0.5) / f)
        d, k = cast(s.x, s.y, s.th + rel, which=True, segs=SEGS[:-8])  # room without the ball: walls behind it
        z = d * np.cos(rel)  # distance along the view axis
        img = np.zeros((250, 250, 3), np.float32)
        img[:] = (205, 200, 195)
        floor_z = f * 0.244 / np.maximum(s.ry - 124.5, 0.5)  # distance of the floor seen in each row
        floor = np.array((70, 95, 120), np.float32) * np.clip(1.25 - floor_z / 6, 0.55, 1.2)[..., None]
        img = np.where((s.ry > 125)[..., None], floor, img)
        for u in range(250):
            if not np.isfinite(z[u]):
                continue
            h = 3.0 if k[u] in TALL else 0.45
            top = int(125 - f * (h - 0.244) / z[u]); bot = int(125 + f * 0.244 / z[u])
            shade = np.clip(1.15 - z[u] / 7, 0.45, 1.1)
            img[max(0, top):max(0, min(250, bot)), u] = np.array(COLS[k[u]], np.float32) * shade
        bx, by = BALL[0] - s.x, BALL[1] - s.y
        fwd, left = bx * math.cos(s.th) + by * math.sin(s.th), -bx * math.sin(s.th) + by * math.cos(s.th)
        if fwd > 0.15 and float(cast(s.x, s.y, np.array([math.atan2(by, bx)]))[0]) >= math.hypot(bx, by) - BALL_R - 0.01:
            cu, cv, rad = 125 - f * left / fwd, 125 + f * (0.244 - BALL_Z) / fwd, f * BALL_R / fwd
            stool = (int(cu), int(cv + rad), int(125 + f * 0.244 / fwd))
            cv2.line(img, stool[:2], (stool[0], stool[2]), (60, 60, 60), max(1, int(f * 0.02 / fwd)))
            dx, dy = (s.rx - cu) / max(rad, 1), (s.ry - cv) / max(rad, 1)
            inside = dx ** 2 + dy ** 2 <= 1
            lit = np.clip(0.55 + 0.6 * np.sqrt(np.clip(1 - dx ** 2 - dy ** 2, 0, 1)) - 0.25 * (dx + dy), 0.35, 1.25)
            spec = np.clip(1 - ((dx + 0.35) ** 2 + (dy + 0.35) ** 2) * 9, 0, 1)[..., None] * 140
            ball = np.array((20, 110, 245), np.float32) * lit[..., None] + spec
            img = np.where(inside[..., None], ball, img)
        boxes = []  # (COCO-80 class index, x, y, w, h) in the 250 px image, for the fake on-camera net
        px, py = person_at(time.monotonic() - s.t0)
        bx2, by2 = px - s.x, py - s.y
        pf, pl = bx2 * math.cos(s.th) + by2 * math.sin(s.th), -bx2 * math.sin(s.th) + by2 * math.cos(s.th)
        if pf > 0.3:
            cu, hw = 125 - f * pl / pf, f * 0.22 / pf
            top, foot, waist = int(125 - f * (PERSON_H - 0.244) / pf), int(125 + f * 0.244 / pf), int(125 - f * (0.9 - 0.244) / pf)
            us = [u for u in range(max(0, int(cu - hw)), min(250, int(cu + hw) + 1)) if not z[u] < pf]
            if us:
                for u in us:  # dark trousers, blue shirt, skin head
                    img[max(0, waist):max(0, min(250, foot)), u] = (60, 50, 45)
                    img[max(0, int(top + 0.15 * (foot - top))):max(0, min(250, waist)), u] = (170, 90, 40)
                    if abs(u - cu) < hw * 0.45:
                        img[max(0, top):max(0, min(250, int(top + 0.15 * (foot - top)))), u] = (120, 150, 200)
                boxes.append((0, us[0], max(top, 0), us[-1] - us[0] + 1, min(foot, 250) - max(top, 0)))
        bx, by = BALL[0] - s.x, BALL[1] - s.y
        bf, bl = bx * math.cos(s.th) + by * math.sin(s.th), -bx * math.sin(s.th) + by * math.cos(s.th)
        if bf > 0.15 and abs(bl / bf) < math.tan(hfov / 2) and float(cast(s.x, s.y, np.array([math.atan2(by, bx)]))[0]) >= math.hypot(bx, by) - BALL_R - 0.01:
            cu, cv, rad = 125 - f * bl / bf, 125 + f * (0.244 - BALL_Z) / bf, f * BALL_R / bf
            boxes.append((32, int(cu - rad), int(cv - rad), int(2 * rad), int(2 * rad)))  # 32 = sports ball
        m = Detection2DArray(); k = 416 / 250  # the OAK-D net's 416 px input
        for c, x, y, w, h in boxes:
            d = Detection2D(); hyp = ObjectHypothesisWithPose(); hyp.hypothesis.class_id, hyp.hypothesis.score = str(c), 0.85
            d.results.append(hyp)
            d.bbox.center.position.x, d.bbox.center.position.y = (x + w / 2) * k, (y + h / 2) * k
            d.bbox.size_x, d.bbox.size_y = w * k, h * k
            m.detections.append(d)
        s.dets.publish(m)
        img = img * s.vig + np.random.normal(0, 3, img.shape)
        img = np.clip(img, 0, 255).astype(np.uint8)
        cv2.putText(img, 'simulated camera', (6, 244), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        s.img.publish(Image(height=250, width=250, encoding='bgr8', step=750, data=img.tobytes()))

    def undock(s, gh):
        time.sleep(1.0); s.docked = False; s.teleport(0.4, 0.0, 0.0); gh.succeed(); return Undock.Result(is_docked=False)

    def do_dock(s, gh):
        """Like the Create3: only from in front of the dock, within ~1.5 m with the beam in sight; drives in over ~3 s."""
        code, _, d = s.beam()
        if not code or d > 1.5:
            gh.abort(); return Dock.Result()
        x0, y0, t0 = s.x, s.y, s.th
        t1 = t0 + math.atan2(math.sin(math.pi - t0), math.cos(math.pi - t0))  # end facing the dock
        for k in range(1, 61):
            f = k / 60; s.teleport(x0 * (1 - f), y0 * (1 - f), t0 + (t1 - t0) * f); time.sleep(0.05)
        s.docked = True; gh.succeed(); return Dock.Result(is_docked=True)


import os, sys
if os.path.exists('/etc/turtlebot4'):  # turtlebot4-setup's config: this is the real robot - fake /odom, /scan would fight it
    sys.exit('demo_robot.py is for the PC only, not the robot')
rclpy.init(); n = Demo()
ex = SingleThreadedExecutor(); ex.add_node(n.g); threading.Thread(target=ex.spin, daemon=True).start()
rclpy.spin(n)

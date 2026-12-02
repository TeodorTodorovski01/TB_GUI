#!/usr/bin/env python3
import os, time, threading, json, math
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import cv2
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import Image, LaserScan, BatteryState
from irobot_create_msgs.action import Undock, Dock
from irobot_create_msgs.msg import DockStatus
import vision

DIR = os.path.dirname(os.path.abspath(__file__))
CALIB = os.path.join(DIR, 'colors.json')
clamp = lambda v, lo, hi: max(lo, min(hi, v))
SHOTS = 4
HFOV = math.radians(69)  # shortcut: OAK-D RGB FOV from spec sheet, measure if LiDAR distance to target looks off
LIDAR_YAW = math.pi / 2  # TB4 rplidar_link faces 90 deg left of base_link (turtlebot4_description); verify: tf2_echo base_link rplidar_link
SAFE_DIST = 0.25         # m, LiDAR: no forward motion if anything this close in front
STOP_DIST = 0.35         # m, LiDAR: target reached (tall objects)
# UI-editable settings (calibration mode): name -> (min, max, type). Values outside are clamped.
LIMITS = {'h_from': (0, 179, int), 'h_to': (0, 179, int), 's_min': (0, 255, int), 's_max': (0, 255, int),
          'v_min': (0, 255, int), 'v_max': (0, 255, int), 'shape_on': (0, 1, int), 'shape_tol': (0.3, 3.0, float),
          'min_size': (0.05, 5.0, float), 'stop_size': (1.0, 50.0, float)}
# min_size / stop_size are % of the image; stop_size: target this big = reached (small balls sit below the LiDAR plane)
DEFAULTS = {'shape_on': 1, 'shape_tol': 1.0, 'min_size': 0.2, 'stop_size': 6.0}

class Bot(Node):
    def __init__(self):
        super().__init__('web_ui')
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.undock_c = ActionClient(self, Undock, '/undock')
        self.dock_c = ActionClient(self, Dock, '/dock')
        self.last, self.moving = 0.0, False
        self.create_timer(0.1, self.watchdog)
        self.bridge, self.frame, self.scan = CvBridge(), None, None
        self.create_subscription(Image, '/oakd/rgb/preview/image_raw',
                                 lambda m: setattr(self, 'frame', self.bridge.imgmsg_to_cv2(m, 'bgr8')), qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', lambda m: setattr(self, 'scan', m), qos_profile_sensor_data)
        self.docked = self.battery = None  # None until the base reports
        self.charging = False
        self.create_subscription(DockStatus, '/dock_status', lambda m: setattr(self, 'docked', m.is_docked), qos_profile_sensor_data)
        self.create_subscription(BatteryState, '/battery_state', self.on_battery, qos_profile_sensor_data)
        self.samples, self.searching, self.turn = [], False, 1.0
        self.lock = threading.Lock()  # STOP and the search step never interleave
        self.stop_until = self.seen = 0.0
        self.goals = []  # dock/undock goals, cancelled by STOP
        c = json.load(open(CALIB)) if os.path.exists(CALIB) else {}
        self.cfg, self.shape = c.get('cfg'), c.get('shape')  # cfg: colour + DEFAULTS keys, None = not calibrated
        self.status = 'calibrated - press Search' if self.ranges else 'not calibrated - press Calibrate'
        self.create_timer(0.1, self.search_step)

    def on_battery(self, m):
        self.battery = round(m.percentage * 100)
        # Create3 leaves power_supply_status at 0 (unknown); current is negative when discharging, positive when charging
        self.charging = m.current > 0.05 or m.power_supply_status == BatteryState.POWER_SUPPLY_STATUS_CHARGING

    def capture(self):
        if self.frame is None:
            return 'no camera image'
        if len(self.samples) >= SHOTS:
            self.samples = []
        self.samples.append(self.frame)  # full frames: colour from the box, shape from the whole object
        r = vision.hsv_range([vision.crop_box(f) for f in self.samples])
        if r is None:
            self.samples.pop()
            return 'no clear colour in the green square - move the object closer so it fills it'
        # live preview after every shot; keeps the user's shape/size settings from before
        self.cfg = {**DEFAULTS, **(self.cfg or {}), **vision.to_cfg(r)}
        self.shape = vision.learn_shape(self.samples, r)
        if len(self.samples) < SHOTS:
            return f'shot {len(self.samples)}/{SHOTS} taken'
        self.save()
        return 'calibrated (colour + shape) - press Search' if self.shape else \
            'calibrated (colour only: object was never fully in view, shape skipped) - press Search'

    @property
    def ranges(self):
        return vision.to_ranges(self.cfg) if self.cfg else None

    def save(self):
        with open(CALIB, 'w') as f:
            json.dump({'cfg': self.cfg, 'shape': self.shape}, f)

    def set(self, q):
        """Apply settings from the UI (query dict), clamped to LIMITS. Unknown keys are ignored."""
        for k, v in q.items():
            if k in LIMITS:
                lo, hi, typ = LIMITS[k]
                try:
                    self.cfg[k] = typ(min(hi, max(lo, float(v[0]))))
                except ValueError:
                    pass

    def blobs(self, f):
        c = self.cfg
        return vision.blobs(f, self.ranges, self.shape if c['shape_on'] else None, c['min_size'] / 100, c['shape_tol'])

    def lidar(self, bearing, half):
        """Closest LiDAR hit within +-half rad of bearing (base frame, + = left)."""
        s = self.scan
        i0 = round((bearing - half - LIDAR_YAW - s.angle_min) / s.angle_increment)
        rs = [s.ranges[(i0 + j) % len(s.ranges)] for j in range(round(2 * half / s.angle_increment) + 1)]
        return min((r for r in rs if s.range_min < r < s.range_max), default=math.inf)

    def render(self, kind):
        """JPEG of the camera with a box on the target ('view') or of the black/white mask ('mask')."""
        f, r = self.frame, self.ranges
        if f is None:
            return None
        if kind == 'mask':
            img = vision.mask(f, r) if r else f[:, :, 0] * 0
        else:
            img, best = f.copy(), True
            for _, _, (x, y, w, h), ok in (self.blobs(f) if r else []):
                # red = target, orange = right colour+shape but smaller, grey = right colour, wrong shape
                col, t = ((0, 0, 255), 2) if ok and best else ((0, 165, 255), 1) if ok else ((160, 160, 160), 1)
                best = best and not ok
                cv2.rectangle(img, (x, y), (x + w, y + h), col, t)
        return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    def stop_search(self, msg):
        self.searching, self.status = False, msg
        self.drive(0.0, 0.0)

    def estop(self):
        """STOP button: end search, cancel dock/undock, zero velocity, ignore drive commands for 0.5 s."""
        with self.lock:
            self.searching, self.status = False, 'STOPPED'
            self.stop_until = time.monotonic() + 0.5  # drop drive requests already in flight
            for g in self.goals:
                g.cancel_goal_async()
            self.goals = []
            self.drive(0.0, 0.0)

    def search_step(self):
        with self.lock:
            if self.searching:
                self._search_step()

    def _search_step(self):
        if time.monotonic() - self.seen > 2.0:  # page polls /api/info every 1 s; silence = no one can press STOP
            return self.stop_search('connection lost - stopped')
        if self.frame is None or self.scan is None:
            return self.stop_search('no camera/LiDAR data')
        hit = next((b[:3] for b in self.blobs(self.frame) if b[3]), None)
        if hit is None:
            self.status = 'searching...'
            return self.drive(0.0, 0.5 * self.turn)
        err, area, _ = hit
        self.turn = -1.0 if err > 0 else 1.0  # if lost, spin toward where it was last seen
        dist = self.lidar(-err * HFOV / 2, math.radians(3))
        if area > self.cfg['stop_size'] / 100 or dist < STOP_DIST:
            return self.stop_search('found it' + (f' ({dist:.2f} m)' if dist < math.inf else ''))
        x = 0.15 * (1 - abs(err)) if self.lidar(0.0, math.radians(20)) > SAFE_DIST else 0.0
        self.status = 'driving to target' + (f' ({dist:.2f} m)' if dist < math.inf else '')
        self.drive(x, clamp(-1.2 * err, -0.8, 0.8))

    def drive(self, x, z):
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x, m.twist.angular.z = x, z
        self.pub.publish(m)
        self.last, self.moving = time.monotonic(), (x != 0 or z != 0)

    def watchdog(self):
        if self.moving and time.monotonic() - self.last > 0.4:
            self.drive(0.0, 0.0)

    def act(self, client, goal):
        if not client.wait_for_server(timeout_sec=1.0):
            return False
        client.send_goal_async(goal).add_done_callback(lambda f: self.goals.append(f.result()))
        return True

bot = None

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def reply(self, code, body, ctype='text/plain'):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == '/':
            with open(os.path.join(DIR, 'index.html'), 'rb') as f:
                return self.reply(200, f.read(), 'text/html; charset=utf-8')
        if u.path == '/api/drive':
            x = clamp(float(q.get('x', ['0'])[0]), -0.1, 0.3)
            z = clamp(float(q.get('z', ['0'])[0]), -1.0, 1.0)
            if time.monotonic() < bot.stop_until:
                return self.reply(200, 'stopped')
            with bot.lock:
                bot.searching = False; bot.drive(x, z)
            return self.reply(200, 'ok')
        if u.path == '/api/stop':
            bot.estop(); return self.reply(200, 'STOPPED')
        if u.path == '/api/info':
            bot.seen = time.monotonic()
            return self.reply(200, json.dumps({'docked': bot.docked, 'battery': bot.battery, 'charging': bot.charging, 'status': bot.status,
                                               'shots': len(bot.samples), 'calibrated': bool(bot.ranges),
                                               'searching': bot.searching}), 'application/json')
        if u.path == '/api/settings':
            return self.reply(200, json.dumps(bot.cfg), 'application/json') if bot.cfg else self.reply(409, 'calibrate first')
        if u.path == '/api/set':  # live; &save=1 also writes colors.json (sent when a slider is released)
            if not bot.cfg:
                return self.reply(409, 'calibrate first')
            bot.set(q)
            if q.get('save') == ['1']:
                bot.save()
            return self.reply(200, json.dumps(bot.cfg), 'application/json')
        if u.path == '/api/capture':
            bot.status = bot.capture(); return self.reply(200, bot.status)
        if u.path == '/api/reset':
            bot.samples, bot.status = [], 'shots cleared'; return self.reply(200, bot.status)
        if u.path == '/api/search':
            if not bot.ranges:
                return self.reply(409, 'calibrate first')
            if bot.docked:
                return self.reply(409, 'undock first')
            bot.searching, bot.status = True, 'searching...'; return self.reply(200, bot.status)
        if u.path == '/api/stream':  # MJPEG, ~10 fps, until the browser closes it
            kind = q.get('k', ['view'])[0]
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=f')
            self.end_headers()
            try:
                while True:
                    jpg = bot.render(kind)
                    if jpg:
                        self.wfile.write(b'--f\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n' % len(jpg) + jpg + b'\r\n')
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError):
                return
        if u.path == '/api/undock':
            ok = bot.act(bot.undock_c, Undock.Goal()); return self.reply(200 if ok else 503, 'undocking...' if ok else 'undock not available')
        if u.path == '/api/dock':
            ok = bot.act(bot.dock_c, Dock.Goal()); return self.reply(200 if ok else 503, 'docking...' if ok else 'dock not available')
        self.reply(404, 'not found')

rclpy.init()
bot = Bot()
threading.Thread(target=rclpy.spin, args=(bot,), daemon=True).start()
# video streams on 8002: browsers allow ~6 connections per host:port, streams must not starve STOP on 8000
threading.Thread(target=ThreadingHTTPServer(('0.0.0.0', 8002), H).serve_forever, daemon=True).start()
ThreadingHTTPServer(('0.0.0.0', 8000), H).serve_forever()

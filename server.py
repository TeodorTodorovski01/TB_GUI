#!/usr/bin/env python3
import os, time, threading, json, math, subprocess, queue
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan, BatteryState
from std_srvs.srv import Empty
from std_msgs.msg import String
from irobot_create_msgs.action import Undock, Dock
# hazard_detection + kidnap_status need enabling in turtlebot4_bringup/config/republisher.yaml (off by default)
from irobot_create_msgs.msg import AudioNote, AudioNoteVector
from builtin_interfaces.msg import Duration
from irobot_create_msgs.msg import DockStatus, HazardDetection, HazardDetectionVector, KidnapStatus, IrIntensityVector, IrOpcode
import vision
import explore
import nn
import runs
from action_msgs.msg import GoalStatus
try:  # Nav2 on the PC (pc/slam.sh): only its message package is needed here; without it the robot drives itself
    from nav2_msgs.action import NavigateToPose
except ImportError:
    NavigateToPose = None
try:  # OAK-D on-camera detections (setup_oakd_nn.sh); without vision_msgs NN mode just stays on the CPU
    from vision_msgs.msg import Detection2DArray
except ImportError:
    Detection2DArray = None
CAM_NN_TOPIC = '/oakd/nn/detections'
PC_NN_TOPIC = '/pc/nn/detections'  # a bigger YOLO on the PC (pc/detect.py), same format as the camera chip's

DIR = os.path.dirname(os.path.abspath(__file__))


def version():
    """'v1.1.0 - branch @ commit' for the page title: VERSION (release number, in git) + version.txt (written by
    deploy.sh / demo.sh), else git, else ''."""
    try:
        with open(os.path.join(DIR, 'VERSION')) as f:
            rel = f.read().strip()
    except OSError:
        rel = ''
    return ' - '.join(p for p in ('v' + rel if rel else '', _build()) if p)


def _build():
    try:
        with open(os.path.join(DIR, 'version.txt')) as f:
            return f.read().strip()
    except OSError:
        pass
    try:
        g = lambda *a: subprocess.run(['git', '-C', DIR, *a], capture_output=True, text=True, timeout=2).stdout.strip()
        return f"{g('rev-parse', '--abbrev-ref', 'HEAD')} @ {g('rev-parse', '--short', 'HEAD')}".strip(' @')
    except (OSError, subprocess.SubprocessError):
        return ''


VERSION = version()
CALIB = os.path.join(DIR, 'colors.json')  # active target, both modes
TARGETS = os.path.join(DIR, 'targets.json')  # saved, named targets: {'color': {name: ...}, 'nn': {name: ...}}
clamp = lambda v, lo, hi: max(lo, min(hi, v))
SHOTS = 4
# Create3 battery: Li-ion 4S, 14.4 V nominal, 26 Wh -> 1.8 Ah (spec; used when the base doesn't report design_capacity).
# A cell is empty at ~3.0 V and full at 4.2 V. Health = full-charge capacity / design: Li-ion counts as worn out at 80 %
DESIGN_AH, CELLS, NOMINAL_V = 1.8, 4, 14.4
BMS_HEALTH = {0: None, 1: 'good', 2: 'overheat', 3: 'dead', 4: 'overvoltage', 5: 'failure', 6: 'cold',
              7: 'watchdog timer', 8: 'safety timer'}  # sensor_msgs/BatteryState power_supply_health
# preview = centre square of the 16:9 picture (i_keep_preview_aspect_ratio: true), so it sees the 69 deg spec FOV x 9/16
HFOV = 2 * math.atan(math.tan(math.radians(69) / 2) * 9 / 16)  # ~42 deg; shortcut: from the spec, camera_info is empty
CAM_X, CAM_Z = -0.06, 0.244  # camera from base_link (tf base_link -> oakd_rgb_camera_optical_frame), looks straight ahead
LIDAR_X, LIDAR_Z = -0.04, 0.193
REVERSE_MAX = 0.10       # m of reversing without driving forward, except manual driving on the drive page. The Create3's
                         # own limit is off (safety_override backup_only, set on the base) because the Pi can't toggle it
STANDBY_AFTER = 60.0     # s: on the dock it sleeps (standby: LiDAR motor off, camera frames not used) right when it
                         # docks, and again this long after the last thing done on the page (Wake, Calibrate, ...)
RUN_SAVE = 10.0          # s between run saves while searching / returning (also at every look-around spot and stop)
RESUME_GAP = 0.18 * RUN_SAVE + 1.0  # m: after a crash the robot may be this far from the last save (search speed x gap)
FOLLOW_DIST, FOLLOW_V, FOLLOW_LOST = 1.0, 0.3, 10.0  # follow person: keep 1 m, at most 0.3 m/s, give up after 10 s
PERSON = 1               # nn.LABELS id of 'person'
NAV2_OFF = 30.0          # s: Nav2 failed or refused a goal -> the robot drives itself for this long
NAV2_STALL = 20.0        # s: Nav2 "driving" but the robot hasn't moved 0.3 m -> counts as failed
SLAM_GAP = 3.0           # s without a correction from the PC: SLAM counts as off (robot on its own odometry)
RESUME_AT = 80           # % battery: a run that went home for a charge carries on by itself (page must be open)
LINK_PAUSE, LINK_HOME = 2.0, 10.0  # s without the page polling: pause the search, then go home and dock
                                   # (return / Find dock carry on; follow person carries on - see link_lost)
FRAME_DT = 1 / 16        # s: at most ~15 frames a second (camera set to 15 fps in oakd_pro.yaml; this guards if it isn't)
DMAP_PX = 800  # drive map picture size (the page shows it up to 600 px wide: sharp on high-DPI screens too)
DMAP_BACK = 0.2  # drive map: robot near the bottom, this part of the map is behind it (index.html BACK: the same)
DMAP_SPANS = (2.0, 3.0, 4.0, 6.0)  # m across the drive map (zoom buttons); each one is drawn and cached separately
RENDER_DT = {'raw': 0.1, 'view': 0.066, 'mask': 0.1, 'drive': 0.066, 'map': 0.2, 'dmap': 0.2}  # s between redraws, shared by all viewers
PASS_W = 0.342 + 0.05    # m, Create3 is 34.2 cm across; openings narrower than this + 5 cm get a red line
LIDAR_YAW = math.pi / 2  # rplidar_link is turned 90 deg left of base_link (checked with tf2_echo base_link rplidar_link)
SAFE_DIST = 0.25         # m, LiDAR: no forward motion if anything this close in front
TARGET_GAP = 0.30        # m from the bumper: the search drives up to the target and stops this far from it
BUMPER = 0.171           # m, Create3 centre to bumper
HALF_W = 0.171 + 0.01    # m, half the corridor the robot needs: Create3 radius + 1 cm LiDAR noise (the +5 cm of
                         # PASS_W is only the drive page's warning line, not for navigating)
NEED = 0.35              # m free (from the bumper) for the local steering to call a direction open
SEARCH_V, RETURN_V = 0.18, 0.2  # m/s top driving speed
LOOK_STEP, LOOK_HOLD = HFOV / 2, 1.0  # look-around: turn half a camera frame, then hold still this long (s)
FAST_TURN = 1.0  # rad/s, Fast map's look-around: one turn in ~6 s instead of ~25 s (blurred frames: may miss small targets)
# shortcut: the hold lets the OAK-D autofocus settle on near and far things and the detector get sharp frames;
# a real focus sweep (depthai manual focus near -> far) only if far targets still come out blurred
# Create3 IR proximity sensors: bearing (rad, + = left) of each. They see low things the LiDAR (19 cm up) misses
# and slow the robot before it touches anything, like a Roomba's light bumper. Value ~0 open, rises steeply close up.
IR_DIR = {'side_left': 1.14, 'left': 0.66, 'front_left': 0.35, 'front_center_left': 0.05,
          'front_center_right': -0.24, 'front_right': -0.59, 'right': -1.14}
IR_SLOW, IR_FULL, IR_WALL = 150, 900, 1500  # start slowing / slowest / mark the spot on the map as an obstacle
# UI-editable settings (calibration mode): name -> (min, max, type). Values outside are clamped.
LIMITS = {'h_from': (0, 179, int), 'h_to': (0, 179, int), 's_min': (0, 255, int), 's_max': (0, 255, int),
          'v_min': (0, 255, int), 'v_max': (0, 255, int), 'shape_on': (0, 1, int), 'shape_tol': (0.3, 3.0, float),
          'min_size': (0.05, 5.0, float), 'stop_size': (1.0, 50.0, float)}
# min_size / stop_size are % of the image; stop_size: target this big = reached, only when its distance can't be measured
DEFAULTS = {'shape_on': 1, 'shape_tol': 1.0, 'min_size': 0.2, 'stop_size': 6.0}
# neural-net mode: min_conf = how sure the net must be, match = how close the colour mix must be (0 = any colour)
LIMITS_NN = {'min_conf': (0.2, 0.95, float), 'match': (0.0, 1.0, float), 'stop_size': (1.0, 50.0, float)}

class Bot(Node):
    def __init__(self):
        super().__init__('web_ui')
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.audio = self.create_publisher(AudioNoteVector, '/cmd_audio', 10)  # Create 3 buzzer (songs)
        # the first message on /cmd_audio after a start never reaches the base (seen on the robot, 2026-12-07): two silent
        # notes at 5 and 10 s, so the first song pressed is not the first message
        self.audio_warm = 0
        def warm():
            self.audio.publish(AudioNoteVector(append=False, notes=[AudioNote(frequency=0, max_runtime=Duration(nanosec=10_000_000))]))
            self.audio_warm += 1
            if self.audio_warm >= 2:
                self.audio_t.cancel()
        self.audio_t = self.create_timer(5.0, warm)
        self.undock_c = ActionClient(self, Undock, '/undock')
        self.dock_c = ActionClient(self, Dock, '/dock')
        self.nav2 = NavigateToPose and ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.nav2_goal, self.nav2_state, self.nav2_h, self.nav2_k, self.nav2_off = None, None, None, 0, 0.0
        self.nav2_prog = (0.0, (0.0, 0.0))  # (time, where) it last moved 0.3 m under Nav2
        self.last, self.moving = 0.0, False
        self.rev_from, self.drive_seen = None, 0.0  # where reversing started; last poll from an open drive page
        self.img_t = self.view_seen = 0.0  # last frame used; last time someone fetched the camera view
        self._bl, self._jpg, self._logged = (None, []), {}, ''  # colour blobs of the last frame; rendered pictures
        self.create_timer(0.1, self.watchdog)
        # Nav2 on the PC can't reach the Create 3 either (USB link only): its commands come as /tbgui/cmd_vel and go
        # to the base only while a Nav2 goal of ours runs; none for 0.5 s (Wi-Fi gap): one stop
        self.nav2_cmd_t = 0.0
        self.create_subscription(TwistStamped, '/tbgui/cmd_vel', self.on_nav2_cmd, 1)
        self.bridge, self.frame, self.scan, self.light = CvBridge(), None, None, vision.Light()
        # one lock for OpenCV/numpy work on shared state (map, camera frame): renders on web threads vs the ROS thread
        # (image, scan, search step). Suspect for heap corruption ('corrupted size vs. prev_size') seen 2026-12-03.
        self.cv = threading.Lock()
        self.img_sub = self.create_subscription(Image, '/oakd/rgb/preview/image_raw', self.on_image, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.pose, self.map, self.mode, self.spots = None, explore.Map(), 'spin', []  # pose = (x, y, yaw) from /odom
        self.path, self.goal, self.bans = [], None, {}  # search: waypoints, spot it is going to, failed goals -> until
        self.crumbs, self.ck, self.cbans = [], 0, {}  # return: crumbs to the dock, the one it heads for, blocked ones
        self.prog, self.blocked, self.pick_t, self._pts, self.steer_w = None, None, 0.0, (None, None), None
        self.odom_sub = self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(HazardDetectionVector, '/hazard_detection', self.on_hazard, qos_profile_sensor_data)
        self.create_subscription(KidnapStatus, '/kidnap_status', self.on_kidnap, qos_profile_sensor_data)
        self.docked = self.battery = None  # None until the base reports
        self.amps = self.volts = self.ah = self.ah_full = self.bat_t = None  # smoothed current, charge (Ah) for the ETA
        self.charging = False
        self.create_subscription(DockStatus, '/dock_status', self.on_dock, qos_profile_sensor_data)
        # dock IR beacon (only published while one is heard, so always on): code -> (time, sensor); omni = somewhere
        # in the dock's beam, front = the dock is straight ahead
        self.beacon, self.seek, self.seek_t, self.dock_vis, self.deaf_until = {}, False, 0.0, False, 0.0
        self.beacon_yaw = None  # (yaw, time): heading when the front receiver last heard the dock = where it is
        self.create_subscription(IrOpcode, '/ir_opcode', self.on_opcode,
                                 qos_profile_sensor_data)
        self.trail, self.route, self.returning, self.bumps = explore.Trail(), [], False, 0
        self.create_subscription(BatteryState, '/battery_state', self.on_battery, qos_profile_sensor_data)
        # 7 front IR proximity sensors (needs ir_intensity enabled in republisher.yaml): 59 msgs/s cost ~18 % of a
        # core just to receive and only the drive page shows them, so sub_ir() subscribes only while it is open
        self.ir, self.ir_sub, self.hz, self._gaps = {}, None, (0.0, []), (None, [])
        self.create_timer(1.0, self.sub_ir)
        self.samples, self.sdets, self.searching, self.turn = [], [], False, 1.0
        self.fast = False  # Fast map: look-arounds in one quick turn, no holding still
        self.stop_k, self.hold_until = -1, 0.0  # look-around: half-frame step it is at, holding still until
        self.asleep = False  # Sleep button: standby off the dock until the next page action
        self.homing, self.kroute, self.kplan_t = False, None, 0.0  # return: homing on the beacon; route_known
        self.pc_req = 0.0  # time.time() the page asked the PC to start SLAM + Nav2 (pc/helper.py polls /api/info)
        self.floor_done = False  # saved floor map laid onto the live map (once per server start: load_floor)
        self.kept = None  # (map.seen, spots, map.off) of the run while homing cleared them (seek_home)
        self.following, self.follow_box, self.follow_seen, self.follow_t0 = False, None, 0.0, 0.0  # follow person
        self.slam_r, self.slam_c0, self.slam_t = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), -1e9  # SLAM correction (on_slam)
        self.create_subscription(PoseStamped, '/slam/map_odom', self.on_slam, 1)
        self.motor_t = 0.0  # last time power_step restarted a silent LiDAR
        self.scan_t, self.lidar_hz = 0.0, 7.0  # last scan; LiDAR turns per second (RPLIDAR ~7 until measured)
        self.sbox = []  # calibration box of each shot (centre x, y, size; fractions): the user can move it per shot
        # Only the ROS thread (rclpy.spin) touches rclpy and the robot state. Web requests hand their work over with
        # call(): rclpy is not thread-safe, and creating/destroying subscriptions or sending action goals from the web
        # threads while the executor waits is the likely cause of the malloc() crashes (server restarts, run lost)
        self.jobs, self.ros_tid = queue.SimpleQueue(), None
        self.gc = self.create_guard_condition(self.run_jobs)
        self.stop_until = self.seen = 0.0
        self.goals = []  # dock/undock goals, cancelled by STOP
        c = json.load(open(CALIB)) if os.path.exists(CALIB) else {}
        self.cfg, self.shape = c.get('cfg'), c.get('shape')  # cfg: colour + DEFAULTS keys, None = not calibrated
        self.det_mode = c.get('mode', 'color') if nn.ok else 'color'  # 'color' or 'nn'
        self.nnt = c.get('nn')  # neural-net target: {'cls', 'hist', 'cfg'}, None = not calibrated
        self.names = c.get('names', {})  # mode -> name of the loaded saved target (None = unsaved calibration)
        self.nnb = (0.0, [], [])  # latest NN result: (time, blobs like vision.blobs, raw detections)
        self.camnn = (0.0, None)  # latest OAK-D on-camera detections: (time, Detection2DArray)
        self.pcnn = (0.0, None)  # latest detections from the PC's net: (time, Detection2DArray)
        if Detection2DArray:
            self.create_subscription(Detection2DArray, CAM_NN_TOPIC, self.on_camnn, 10)
            self.create_subscription(Detection2DArray, PC_NN_TOPIC, self.on_pcnn, 10)
        self.status = 'calibrated - press Search' if self.calibrated else 'not calibrated - press Calibrate'
        threading.Thread(target=self.nn_loop, daemon=True).start()
        self.create_timer(0.1, self.search_step)
        # standby (docked + idle): LiDAR motor off and no camera frames taken in. The web server keeps running, so the
        # page wakes it. The camera itself stays on: /oakd/stop_camera never returns on this robot's driver and
        # start_camera then hangs (camera gone until the turtlebot4 service restarts)
        self.standby, self.active_t = False, 0.0  # 0: starting up on the dock sleeps at once too
        self.lidar_c = {False: self.create_client(Empty, '/stop_motor'), True: self.create_client(Empty, '/start_motor')}
        self.create_timer(2.0, self.power_step)
        self.state_pub = self.create_publisher(String, '/tbgui/state', 1)  # the PC records while active (pc/record.py)
        # the Create 3 is only on the robot's USB link, so the PC can't see its topics: odometry + IR passed on for
        # pc/slam_relay.py (odom TF for SLAM / Nav2) and the bags. Own names: the PC's copies must never come back here
        self.odom_pub = self.create_publisher(Odometry, '/tbgui/odom', qos_profile_sensor_data)
        self.ir_pub, self.ir_pub_t = self.create_publisher(IrIntensityVector, '/tbgui/ir_intensity', qos_profile_sensor_data), 0.0
        self.create_timer(1.0, self.pub_state)
        # runs (runs.py): the current run's folder, its state for the next save ('searching', 'battery' = went home to
        # charge, 'stopped'), last save; dock pose at the last undock (re-lines the map up when a run carries on)
        self.run, self.run_kind, self.run_t, self.dock_pose = None, None, 0.0, None
        self.run_info, self.disk_kind, self.auto_t, self.auto_off, self.pending_start = {}, None, None, None, None
        self.save_seq, self.search_t, self.pose_t, self.dock_wait = 0, 0.0, 0.0, False
        self.run_docked = False  # docked since the run's last search: its map may be in an old odom frame -> resume()
        threading.Thread(target=self.runs_loop, name='runs', daemon=True).start()
        # run_info: newest run for the page; disk_kind: its saved state; auto_t: when the automatic carry-on undocks;
        # auto_off: run whose carry-on STOP cancelled (Search still carries it on); pending_start: undocked for it, at

    def call(self, fn, timeout=3.0, keep=False):
        """Run fn() on the ROS thread and return its result (exceptions re-raised here). TimeoutError if the ROS
        thread doesn't get to it in time."""
        if threading.get_ident() == self.ros_tid:
            return fn()
        job = [fn, threading.Event(), None, None, False]  # fn, done, result, error, cancelled
        self.jobs.put(job)
        self.gc.trigger()  # wakes the executor now: no polling timer
        if not job[1].wait(timeout):
            job[4] = not keep  # not started yet: never run it (the user already got 'busy'); keep = STOP: always runs
            raise TimeoutError('ROS thread busy')
        if job[3]:
            raise job[3]
        return job[2]

    def run_jobs(self):
        self.ros_tid = threading.get_ident()
        while True:
            try:
                job = self.jobs.get_nowait()
            except queue.Empty:
                return
            if job[4]:
                continue
            try:
                job[2] = job[0]()
            except Exception as e:
                job[3] = e
            job[1].set()

    def sub_ir(self):
        want = self.searching or self.returning or self.following or time.monotonic() - self.drive_seen < 3
        if want and self.ir_sub is None:
            self.ir_sub = self.create_subscription(
                IrIntensityVector, '/ir_intensity', self.on_ir, qos_profile_sensor_data)
        elif not want and self.ir_sub is not None:
            self.destroy_subscription(self.ir_sub)
            self.ir_sub, self.ir = None, {}

    def on_ir(self, m):
        self.ir = {r.header.frame_id[13:]: r.value for r in m.readings}
        now = time.monotonic()
        if now - self.ir_pub_t > 0.1:  # to the PC at 10/s, not 59
            self.ir_pub_t = now
            self.ir_pub.publish(m)

    def reset_sensors(self):
        """Drive page Reset: subscribe IR and odometry again and drop the old readings."""
        if self.ir_sub is not None:
            self.destroy_subscription(self.ir_sub)
        self.ir_sub, self.ir = None, {}
        if self.odom_sub is not None:
            self.destroy_subscription(self.odom_sub)
            self.odom_sub = self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.sub_ir()
        self.status = 'sensors reset (IR, odometry)'

    def on_image(self, m):
        now = time.monotonic()
        if now - self.img_t < FRAME_DT:
            return
        self.img_t = now
        f = self.bridge.imgmsg_to_cv2(m, 'bgr8')
        with self.cv:
            self.light.update(f)
            self.frame = self.light.apply(f)  # colour-corrected: everything (view, calibration, both detectors) uses this

    @property
    def light_k(self):
        """Scene brightness now / at calibration (1 = same light, or calibrated before this existed)."""
        ref = (self.cfg or {}).get('ref_v')
        return clamp(self.light.bright / ref, 0.5, 2.0) if ref and self.light.bright else 1.0

    def on_scan(self, m):
        self.scan = m
        now = time.monotonic()  # the driver sends one scan per turn: arrival rate = how fast the LiDAR spins (page sweep)
        if 0.03 < now - self.scan_t < 1.0:
            self.lidar_hz = 0.8 * self.lidar_hz + 0.2 / (now - self.scan_t)
        self.scan_t = now
        if self.pose:
            with self.cv:
                self.map.update(self.pose, m.ranges, m.angle_min, m.angle_increment, LIDAR_YAW)

    def power_step(self):
        """Standby on the dock: right after docking (on_dock), else STANDBY_AFTER after the last page action; awake
        whenever it is off the dock (e.g. undocked from the Create3's button) or something was done on the page."""
        self.check_runs()
        now = time.monotonic()
        if not self.standby and now - self.scan_t > 5.0 and now - self.motor_t > 10.0:
            # awake but no scans: motor left stopped (server restarted during standby, LiDAR driver restarted)
            self.motor_t = now
            if self.lidar_c[True].service_is_ready():
                self.lidar_c[True].call_async(Empty.Request())
                self.get_logger().warn('no LiDAR scans while awake - starting its motor')
        idle = self.asleep or (self.docked is True and not (self.searching or self.returning)
                               and time.monotonic() - self.active_t > STANDBY_AFTER)
        if idle and not self.standby:
            self.set_power(False)
        elif not idle and self.standby and self.docked is not True:
            self.set_power(True)

    # ---- runs: saved on the USB stick, carried on after a crash, a page reload or a charging break ----
    def target_id(self):
        """What the search looks for: a run only carries on for the same target."""
        m, n = self.det_mode, self.names.get(self.det_mode)
        if self.seek:
            return 'home:dock'
        if n:
            return f'{m}:{n}'
        return f'{m}:' + (json.dumps((self.nnt or {}).get('cls')) if m == 'nn' else f"{(self.cfg or {}).get('h_from')}-{(self.cfg or {}).get('h_to')}")

    def start_search(self, new=False, seek=False, fast=False):
        """Search button: carry on with the newest run if it isn't over and looks for the same target, else run N+1.
        seek: Find dock - the same coverage search, the dock's IR beacon is the target (no camera, no calibration)."""
        self.fast = fast and not seek  # also switches a running search
        if self.searching and self.run and self.seek == seek:
            return  # pressed again (double click, 2nd tab): keep going
        self.seek, self.homing = seek, False
        if self.kept is not None:  # homing is over: the run's own checked floor + look-arounds come back
            self.map.seen[:], self.spots = self.kept_seen(), self.kept[1]
            self.kept = None
        base, where = runs.root()
        last = runs.latest(base)
        msg = None
        if runs.is_open(last):
            if new or runs.meta(last).get('target') != self.target_id():
                pass
            elif last == self.run and not self.run_docked:  # stopped by itself, never docked since: live map is newest
                msg = f'carrying on with {os.path.basename(last)} ({len(self.spots)} look-around spots done)'
            else:
                msg = self.resume(last)
                if msg is False:
                    return  # can't fit the saved map: the user decides (status says why)
            if msg is None:
                runs.end(last, 'not carried on: a new run was started')
        self.path, self.goal, self.bans = [], None, {}
        self.spun, self.last_yaw = 0.0, self.pose[2] if self.pose else 0.0
        if msg is None:
            self.mode, self.spots = 'spin', []
            self.map.seen[:] = False  # new search: nothing checked yet
            self.load_floor(base)
            meta = {'target': self.target_id(), 'mode': 'dock' if seek else self.det_mode, 'name': self.names.get(self.det_mode)}
            try:
                self.run = runs.new(base, meta)
            except OSError as e:  # stick failed after root() checked it: RAM
                self.get_logger().error(f'run on {where}: {e}')
                where = 'RAM'
                self.run = runs.new(runs.root(ram=True)[0], meta)
            msg = f'searching... ({os.path.basename(self.run)}, saved on {where}' + (' only - no USB stick' if where == 'RAM' else '') + ')'
        else:
            self.mode = 'plan'  # the spots it already looked around at are in the map
        self.searching, self.status, self.run_kind = True, msg, 'searching'
        self.search_t, self.auto_off, self.run_docked = time.monotonic(), None, False
        runs.log(self.run, msg)
        self.save_run()

    def resume(self, run):
        """Load a saved run. Docked + undocked since: the odom frame may have moved (base restarted / drift), so the
        map is moved from the old dock pose to the new one. Otherwise (server.py restarted mid-search) it is the same
        frame: the breadcrumbs come back too. Message, or None if it can't carry on."""
        try:
            st, arrays = runs.load(run)
        except Exception as e:
            self.get_logger().warn(f'run {run}: {e}')
            return None
        m = explore.Map()
        for k, v in arrays.items():
            setattr(m, k, v)
        m.origin, m.n = st['origin'] and tuple(st['origin']), st['n']
        old = st.get('dock') and tuple(st['dock'])
        if self.dock_pose and old and tuple(self.dock_pose) != old:  # undocked again since that save
            f = m.moved(old, self.dock_pose)
            self.spots = [f(*p) for p in st['spots']]
        else:
            old_r = tuple(st.get('slam_r') or (0.0, 0.0, 0.0))  # runs before 1.1.1: raw odom
            f = m.moved(old_r, self.slam_r) if old_r != tuple(self.slam_r) else (lambda x, y: (x, y))
            st['spots'], st['trail'] = [f(*p) for p in st['spots']], [f(*p) for p in st['trail']]
            if st.get('pose'):
                st['pose'] = f(*st['pose'][:2])
            d = math.dist(st['pose'][:2], self.pose[:2]) if st.get('pose') and self.pose else 0.0
            if d > RESUME_GAP:  # base restarted off the dock? the old map doesn't fit any more
                self.status = (f'{os.path.basename(run)} was saved {d:.1f} m from here (base restarted?) - '
                               f'drive back there and press Carry on, or press New run')
                return False
            self.spots = [tuple(p) for p in st['spots']]
            self.trail.pts = [tuple(p) for p in st['trail']] + self.trail.pts
            if old and old_r != tuple(self.slam_r):  # a pose (with yaw): same correction as the map
                old = compose(self.slam_r, compose(inverse(old_r), old))
            self.dock_pose = self.dock_pose or old
        self.map, self.run = m, run
        return f'carrying on with {os.path.basename(run)} ({len(self.spots)} look-around spots done)'

    def load_floor(self, base):
        """New run: the last runs' floor map (fixed walls, floor, driven floor) onto the live map, once per server
        start, lined up by the dock - the one fixed point both share. Needs the dock pose (or the robot on the dock)."""
        at = self.dock_pose or (self.pose if self.docked else None)
        if self.floor_done or not at:
            return
        self.floor_done = True
        try:
            meta, arrays = runs.load_floor(base)
        except FileNotFoundError:
            return
        except Exception as e:
            return self.get_logger().warn(f'floor map: {e}')
        if self.map.origin is None:
            self.map.cell(at[0], at[1])
        self.map.add_floor(arrays, meta['origin'], meta['dock'], at)
        self.get_logger().info('floor map from the last runs loaded')

    def save_run(self, end=None):
        """Snapshot now (ROS thread), write in the background: a slow USB stick must not stall driving.
        end = (reason, found) closes the run."""
        if not self.run:
            return
        st = {'kind': self.run_kind, 'status': self.status, 'origin': self.map.origin, 'n': self.map.n,
              'spots': self.spots, 'trail': self.trail.pts, 'dock': self.dock_pose, 'pose': self.pose, 'battery': self.battery,
              'slam_r': self.slam_r}
        arrays = {k: v.copy() for k, v in vars(self.map).items() if isinstance(v, np.ndarray)}
        if self.kept is not None:  # homing: save the run's checked floor + look-arounds, not the homing's
            arrays['seen'], st['spots'] = self.kept_seen(), list(self.kept[1])
        self.save_seq += 1
        floor = self.dock_pose and (self.map.origin, self.dock_pose, {k: arrays[k] for k in explore.FLOOR})
        seq, run, line = self.save_seq, self.run, f'saved: {self.run_kind}' + (f', END: {end[0]}' if end else '') + f' | battery {self.battery} % | ' + runs.health()

        def write():
            try:
                runs.save(run, st, arrays, seq)
                runs.log(run, line)
                if floor:
                    runs.save_floor(os.path.dirname(run), *floor)
            except Exception as e:
                self.get_logger().error(f'run save {run}: {e}')
        threading.Thread(target=write, name='run-save', daemon=True).start()
        self.run_t = time.monotonic()
        if end:  # over at once (runs.end writes end.json in the background)
            runs.end(run, *end)
            self.run = None
            if self.run_info.get('name') == os.path.basename(run):
                self.run_info = {**self.run_info, 'open': False, 'same': False}

    def end_run(self, reason, found=False):
        """Run over (found / STOP / searched everywhere): end.json, so it isn't carried on."""
        self.run_kind = 'over'
        self.save_run((reason, found))

    def scan_runs(self):
        """Disk part, every 2 s on the runs_loop thread (a slow or hanging USB stick must not stall the ROS thread):
        newest run for the page, and whether it went home to charge."""
        base, where = runs.root()
        last = runs.latest(base)
        open_ = runs.is_open(last)
        same = bool(open_ and runs.meta(last).get('target') == self.target_id())
        kind = None
        if same and self.docked is True and (self.battery or 0) >= RESUME_AT:
            try:
                kind = runs.load(last)[0].get('kind')
            except Exception:
                pass
        self.run_info, self.disk_kind = {'name': last and os.path.basename(last), 'open': open_, 'same': same, 'where': where}, kind

    def runs_loop(self):
        while True:
            try:
                self.scan_runs()
            except Exception as e:
                self.get_logger().error(f'runs: {e}')
            time.sleep(2.0)

    def check_runs(self):
        """Every 2 s (ROS thread): automatic carry-on after charging. Run went home for a charge, battery >= RESUME_AT,
        docked, page open -> wake up (LiDAR spins up, odometry fresh for the dock pose) + 10 s notice, then undock;
        the search starts once it is off the dock (set_dock)."""
        now, ri = time.monotonic(), self.run_info
        if self.pending_start and now - self.pending_start > 5.0:  # undocked, but /dock_status never said so
            self.pending_start = None
            self.start_search()
            return
        ready = (ri.get('same') and ri['name'] != self.auto_off and self.disk_kind == 'battery' and self.docked is True
                 and not (self.searching or self.returning or self.pending_start) and self.calibrated
                 and (self.battery or 0) >= RESUME_AT and now - self.seen < LINK_PAUSE and self.undock_c.server_is_ready())
        if not ready:
            self.auto_t = None
        elif self.auto_t is None:
            self.auto_t = now + 10.0
            self.wake()
            self.status = f'charged to {self.battery} % - carrying on with {ri["name"]} in 10 s (STOP cancels)'
        elif now >= self.auto_t:
            self.auto_t = None
            self.wake()
            self.undock_then(lambda: setattr(self, 'pending_start', time.monotonic()))
            self.status = f'undocking to carry on with {ri["name"]}'

    def undock_then(self, fn):
        """Undock, then fn() on the ROS thread when the undock succeeded (not when STOP cancelled it)."""
        def accepted(f):
            h = f.result()
            self.goals.append(h)
            if h.accepted:
                h.get_result_async().add_done_callback(lambda r: r.result().status == GoalStatus.STATUS_SUCCEEDED and fn())
        self.undock_c.send_goal_async(Undock.Goal()).add_done_callback(accepted)

    def wake(self):
        """Something was done on the page: stay awake for STANDBY_AFTER, and wake up now if in standby."""
        self.active_t, self.asleep = time.monotonic(), False
        if self.standby:
            self.set_power(True)

    def set_power(self, on):
        self.standby, self.motor_t = not on, time.monotonic()  # power_step's silent-LiDAR check waits for spin-up
        c = self.lidar_c[on]
        if c.service_is_ready():
            c.call_async(Empty.Request())
        else:
            self.get_logger().warn(f'{c.srv_name} not available')
        # camera frames and odometry (20/s, ~9 % CPU just to receive) aren't needed on the dock
        for attr, topic, typ, cb in (('img_sub', '/oakd/rgb/preview/image_raw', Image, self.on_image),
                                     ('odom_sub', '/odom', Odometry, self.on_odom)):
            if on and getattr(self, attr) is None:
                setattr(self, attr, self.create_subscription(typ, topic, cb, qos_profile_sensor_data))
            elif not on and getattr(self, attr) is not None:
                self.destroy_subscription(getattr(self, attr))
                setattr(self, attr, None)
        threading.Thread(target=cpu_governor, args=('ondemand' if on else 'powersave',), daemon=True).start()  # sudo: slow
        if not on:
            self.frame, self.scan = None, None  # no stale picture / scan while off
        self.status = ('woke up - LiDAR spinning up (a few seconds)' if on else
                       'standby: LiDAR off, camera not used, so it charges faster - press Wake, or just Undock / Calibrate')
        self.get_logger().info(self.status)

    def set_dock(self, pose):
        """Off the dock: breadcrumbs start here, dock pose for runs; a pending carry-on starts now."""
        self.trail, self.dock_pose, self.dock_wait = explore.Trail(pose[:2]), pose, False
        if self.pending_start:
            self.pending_start = None
            self.start_search()

    def on_camnn(self, m):
        try:
            nn.from_camera(m, 250, 250)  # only messages it can read count: unreadable ones leave the CPU net on
        except Exception as e:
            if self.camnn[1] is not None or not getattr(self, '_camnn_err', False):
                self.get_logger().error(f'OAK-D detections unreadable, using the CPU net: {e}')
            self._camnn_err, self.camnn = True, (0.0, None)
            return
        self.camnn = (time.monotonic(), m)

    def on_pcnn(self, m):
        try:
            nn.from_camera(m, 250, 250)
        except Exception as e:
            if self.pcnn[1] is not None:
                self.get_logger().error(f'PC detections unreadable: {e}')
            self.pcnn = (0.0, None)
            return
        self.pcnn = (time.monotonic(), m)

    def on_slam(self, m):
        """map -> odom from slam_toolbox on the PC (pc/slam.sh). The pose used everywhere is R * odom with
        R = C0^-1 * C: the change since SLAM came (back) - no jump when it starts, when the PC returns with a new map,
        or when it goes away (R is kept, odometry carries on: the robot's own navigation as without the PC)."""
        p, q = m.pose.position, m.pose.orientation
        c, now = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))), time.monotonic()
        if now - self.slam_t > SLAM_GAP:  # first message, or back after a gap: re-anchor so the pose stays put
            self.slam_c0 = compose(c, inverse(self.slam_r))
            self.get_logger().info('SLAM from the PC: on')
        self.slam_r, self.slam_t = compose(inverse(self.slam_c0), c), now

    @property
    def slam_on(self):
        return time.monotonic() - self.slam_t < SLAM_GAP

    def on_odom(self, m):
        self.odom_pub.publish(m)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.pose = compose(self.slam_r, (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))))
        self.pose_t = time.monotonic()
        if self.dock_wait:
            self.set_dock(self.pose)
        if self.docked is False:
            self.trail.add(self.pose[0], self.pose[1], self.map.clear)  # breadcrumbs (SLAM-corrected, like the map)

    def on_dock(self, m):
        if self.docked and not m.is_docked:  # just left the dock: new trail starts here
            if self.pose and time.monotonic() - self.pose_t < 0.5:
                self.set_dock(self.pose)
            else:  # pose from before standby (odom wasn't subscribed): take the first fresh one
                self.dock_wait = True
        elif m.is_docked and self.docked is False:  # just docked: trail done, go to sleep now
            if self.run:  # its final state, before the odom frame may move while charging
                self.run_docked = True
                self.save_run()
            self.trail, self.route = explore.Trail(), []
            self.active_t = 0.0
        self.docked, self.dock_vis = m.is_docked, m.dock_visible

    def start_return(self, msg):
        """Head home crumb by crumb (on the ROS thread). False if there is no trail."""
        if not self.trail.pts or self.pose is None:
            return False
        s = self.trail.pts[0]  # where it undocked = the dock
        self.crumbs = [p for p in self.trail.pts if math.dist(p, s) >= explore.Trail.DOCK_GAP]
        self.ck, self.cbans, self.pick_t = len(self.crumbs) - 1, {}, 0.0
        self.prog, self.blocked = (time.monotonic(), self.pose[:2]), None
        self.route, self.kroute, self.kplan_t, self.homing = self.crumbs[::-1], None, 0.0, False
        self.searching, self.returning, self.mode, self.status = False, True, 'home', msg
        return True

    def on_hazard(self, m):
        """Bumper / cliff / stall: back off and pick a new way. Wheel drop: stop the search."""
        kinds = {d.type for d in m.detections}
        if m.detections:  # for the drive page: which side bumped / saw a cliff
            self.hz = (time.monotonic(), [(d.type, d.header.frame_id) for d in m.detections])
        if not (self.searching or self.returning or self.following):
            return  # manual driving: the Create3's own reflexes handle it
        if HazardDetection.WHEEL_DROP in kinds:
            return self.stop_search('wheel dropped (lifted?) - stopped')
        if kinds & {HazardDetection.BUMP, HazardDetection.CLIFF, HazardDetection.STALL} and self.mode != 'backoff':
            if self.pose:  # mark where it was hit: the side bumpers report themselves
                side = {'bump_left': 1.0, 'bump_front_left': 0.5, 'bump_front_right': -0.5, 'bump_right': -1.0}
                a = max((side.get(d.header.frame_id, 0.0) for d in m.detections), key=abs, default=0.0)
                self.map.mark_ahead((self.pose[0], self.pose[1], self.pose[2] + a))
            self.bumps += self.returning
            if self.bumps > 3:
                return self.stop_search('bumped 4 times on the way home - stopped, drive it manually')
            self.mode, self.until, self.status = 'backoff', time.monotonic() + 1.0, 'bump/cliff - backing off'
            self.drive(0.0, 0.0)

    def on_kidnap(self, m):
        if m.is_kidnapped and (self.searching or self.returning):
            self.stop_search('robot lifted - stopped')

    def on_battery(self, m):
        self.battery = round(m.percentage * 100)
        # Create3 leaves power_supply_status at 0 (unknown); current is negative when discharging, positive when charging
        self.charging = m.current > 0.05 or m.power_supply_status == BatteryState.POWER_SUPPLY_STATUS_CHARGING
        now = time.monotonic()
        k = 1.0 if self.amps is None else min(1.0, (now - self.bat_t) / 30.0)  # ~30 s average: the reading jumps
        self.amps = m.current if self.amps is None else self.amps + k * (m.current - self.amps)
        self.volts, self.ah, self.ah_full, self.bat_t = m.voltage, m.charge, m.capacity, now
        self.bat_msg = m

    def battery_health(self):
        """Battery details for the page's battery drop-down (None until the base reports)."""
        m = getattr(self, 'bat_msg', None)
        if m is None:
            return None
        num = lambda v: v if isinstance(v, (int, float)) and math.isfinite(v) else None
        design = num(m.design_capacity) if num(m.design_capacity) and m.design_capacity > 0.1 else DESIGN_AH
        full, now_ah, v, a = num(m.capacity), num(m.charge), num(m.voltage), num(m.current)
        soh = round(100 * full / design) if full and full > 0.1 else None
        return {'soh': soh, 'grade': None if soh is None else 'good' if soh >= 80 else 'worn' if soh >= 60 else 'replace',
                'full_ah': full and round(full, 2), 'design_ah': round(design, 2), 'design_spec': design == DESIGN_AH,
                'ah': now_ah and round(now_ah, 2), 'wh_left': now_ah and round(now_ah * NOMINAL_V, 1),
                'volts': v and round(v, 2), 'cell_v': v and round(v / CELLS, 2),
                'cells': [round(c, 2) for c in m.cell_voltage if num(c)] if m.cell_voltage else [],
                'amps': a and round(a, 2), 'watts': v and a and round(v * a, 1),
                'temp': num(m.temperature) and round(m.temperature, 1), 'bms': BMS_HEALTH.get(m.power_supply_health),
                'pi': pi_power()}

    def battery_eta(self):
        """(watts in (+) or out (-), minutes to full when charging / to empty otherwise) from /battery_state:
        the Create3 reports charge and capacity in Ah. None if unknown or the current is ~0.
        shortcut: straight-line estimate; real charging slows down near full, so the last ~10 % take longer."""
        if self.amps is None or not self.ah_full or abs(self.amps) < 0.02:
            return None, None
        left = (self.ah_full - self.ah) if self.amps > 0 else self.ah
        return round(self.amps * self.volts, 1), max(0, round(left / abs(self.amps) * 60))

    @property
    def nn_src(self):
        """Where the detections come from: 'pc' (the PC's bigger net, pc/detect.py) while it sends them, else 'camera'
        (the OAK-D's own chip, setup_oakd_nn.sh), else 'cpu' (the Pi)."""
        return self.ext_dets()[0]

    def ext_dets(self):
        """(source, Detection2DArray or None): the freshest outside detector, the PC first."""
        now = time.monotonic()
        for src, (t, m) in (('pc', self.pcnn), ('camera', self.camnn)):
            if m is not None and now - t < 1.0:
                return src, m
        return 'cpu', None

    def cam_dets(self, f):
        """The OAK-D's latest detections for frame f, None when it sends none (not set up / stale)."""
        m = self.ext_dets()[1]
        return None if m is None else nn.from_camera(m, f.shape[1], f.shape[0])

    def nn_loop(self):
        """Neural net on the newest frame. On the OAK-D's chip when it sends detections (free for the Pi: every new
        result is used); else on the CPU: flat out (~3/s) while searching, 1/s while someone only watches the camera
        view, not at all otherwise (it's the most CPU-hungry part: ~1 core while running)."""
        done = None
        while True:
            f, t0 = self.frame, time.monotonic()
            nn_mode = self.det_mode == 'nn' and (self.searching and not self.seek or t0 - self.view_seen < 2)
            if f is None or not (nn_mode or self.following):  # follow person needs the net in colour mode too
                time.sleep(0.2)
                continue
            cam = self.ext_dets()[1]
            try:
                dets = self.cam_dets(f)
                if dets is not None and cam is done:
                    time.sleep(0.05)  # camera result already used: wait for the next one
                    continue
                done, dets, t = cam, nn.detect(f) if dets is None else dets, self.nnt
                self.nnb = (time.monotonic(), nn.blobs(f, t, dets, t['cfg']) if t and self.det_mode == 'nn' else [], dets)
            except Exception as e:  # keep the thread alive; search sees no target
                self.get_logger().error(f'nn: {e}')
                time.sleep(1.0)
            if not (self.searching or self.following) and self.nn_src == 'cpu':
                time.sleep(max(0.0, 1.0 - (time.monotonic() - t0)))

    @property
    def calibrated(self):
        return bool(self.ranges) if self.det_mode == 'color' else bool(self.nnt)

    @property
    def tcfg(self):
        """Settings of the active mode (what the fine-tune sliders change)."""
        return self.cfg if self.det_mode == 'color' else self.nnt and self.nnt['cfg']

    def capture(self, box=(0.5, 0.5, vision.BOX)):
        if self.frame is None:
            return 'no camera image'
        if len(self.samples) >= SHOTS:
            self.samples, self.sdets = [], []
        self.sbox = self.sbox[:len(self.samples)] + [box]  # samples may have been cleared / popped: realign
        if self.det_mode == 'nn':
            return self.capture_nn()
        self.samples.append(self.frame)  # full frames: colour from the box, shape from the whole object
        r = vision.hsv_range([vision.crop_box(f, b) for f, b in zip(self.samples, self.sbox)])
        if r is None:
            self.samples.pop()
            return 'no clear colour in the green square - move the object closer so it fills it'
        # live preview after every shot; keeps the user's shape/size settings from before
        self.cfg = {**DEFAULTS, **(self.cfg or {}), **vision.to_cfg(r),
                    'ref_v': round(sum(map(vision.brightness, self.samples)) / len(self.samples), 1)}
        self.shape = vision.learn_shape(self.samples, r, [b[:2] for b in self.sbox])
        self.names['color'] = None
        if len(self.samples) < SHOTS:
            return f'shot {len(self.samples)}/{SHOTS} taken'
        self.save()
        return 'calibrated (colour + shape) - press Search' if self.shape else \
            'calibrated (colour only: object was never fully in view, shape skipped) - press Search'

    def capture_nn(self):
        f = self.frame
        self.samples.append(f)
        d = self.cam_dets(f)  # calibrate with the same net the search will use
        self.sdets.append(nn.detect(f) if d is None else d)
        t = nn.learn(self.samples, self.sdets, [b[:2] for b in self.sbox])
        if isinstance(t, str):
            self.samples.pop(), self.sdets.pop()
            return t
        self.nnt = {**t, 'cfg': {**nn.DEFAULTS, **((self.nnt or {}).get('cfg') or {})}}
        self.names['nn'] = None
        if len(self.samples) < SHOTS:
            return f'shot {len(self.samples)}/{SHOTS} taken - it sees: {nn.name(t)}'
        self.save()
        return f'calibrated: {nn.name(t)} + its colours - name it and Save, or press Search'

    @property
    def ranges(self):
        return vision.to_ranges(self.cfg, self.light_k) if self.cfg else None

    def save(self):
        with open(CALIB, 'w') as f:
            json.dump({'cfg': self.cfg, 'shape': self.shape, 'mode': self.det_mode, 'nn': self.nnt, 'names': self.names}, f)

    def targets(self):
        return json.load(open(TARGETS)) if os.path.exists(TARGETS) else {'color': {}, 'nn': {}}

    def write_targets(self, t):
        with open(TARGETS + '.tmp', 'w') as f:  # write + rename: a crash mid-write can't wipe the saved targets
            json.dump(t, f)
        os.replace(TARGETS + '.tmp', TARGETS)

    def save_target(self, name):
        t = self.targets()
        t[self.det_mode][name] = {'cfg': self.cfg, 'shape': self.shape} if self.det_mode == 'color' else self.nnt
        self.write_targets(t)
        self.names[self.det_mode] = name
        self.save()

    def load_target(self, mode, name):
        v = self.targets()[mode].get(name)
        if v is None:
            return False
        if mode == 'color':
            self.cfg, self.shape = {**DEFAULTS, **v['cfg']}, v['shape']
        else:
            self.nnt = {**v, 'cfg': {**nn.DEFAULTS, **v['cfg']}}
        self.det_mode, self.names[mode], self.samples, self.sdets = mode, name, [], []
        self.save()
        return True

    def set(self, q):
        """Apply settings from the UI (query dict) to the active mode, clamped to its limits. Unknown keys are ignored."""
        limits, cfg = (LIMITS if self.det_mode == 'color' else LIMITS_NN), self.tcfg
        for k, v in q.items():
            if k in limits:
                lo, hi, typ = limits[k]
                try:
                    cfg[k] = typ(min(hi, max(lo, float(v[0]))))
                except ValueError:
                    pass

    def blobs(self, f):
        if self.det_mode == 'nn':  # from nn_loop (slightly older frame); stale = nothing seen
            t, b, _ = self.nnb
            return b if time.monotonic() - t < 1.0 else []
        if self._bl[0] is not f:  # once per frame, shared by the search and the video view
            c = self.cfg
            self._bl = (f, vision.blobs(f, self.ranges, self.shape if c['shape_on'] else None, c['min_size'] / 100, c['shape_tol']))
        return self._bl[1]

    def lidar(self, bearing, half):
        """Closest LiDAR hit within +-half rad of bearing (base frame, + = left)."""
        s = self.scan
        i0 = round((bearing - half - LIDAR_YAW - s.angle_min) / s.angle_increment)
        rs = [s.ranges[(i0 + j) % len(s.ranges)] for j in range(round(2 * half / s.angle_increment) + 1)]
        return min((r for r in rs if s.range_min < r < s.range_max), default=math.inf)

    def gaps(self):
        """Openings too narrow for the robot, from the latest scan (worked out once per scan)."""
        s = self.scan
        if s is None:
            return []
        if self._gaps[0] is not s:
            self._gaps = (s, explore.narrow_gaps(s.ranges, s.angle_min, s.angle_increment, LIDAR_YAW, LIDAR_X, PASS_W))
        return self._gaps[1]

    def render_drive(self, f):
        """Drive view: camera at 2x with the too-narrow openings drawn where the LiDAR saw them."""
        h, w = f.shape[:2]
        k, focal = 2, (w / 2) / math.tan(HFOV / 2)
        img = cv2.resize(f, (w * k, h * k), interpolation=cv2.INTER_LINEAR)

        def px(p):  # robot frame point at LiDAR height -> image pixel (pinhole camera, looking straight ahead)
            d = p[0] - CAM_X
            return None if d < 0.15 else (int(k * (w / 2 - focal * p[1] / d)), int(k * (h / 2 + focal * (CAM_Z - LIDAR_Z) / d)))
        for p, q in self.gaps():
            a, b = px(p), px(q)
            if a and b:
                ok, a, b = cv2.clipLine((0, 0, w * k, h * k), a, b)
                if ok:
                    cv2.line(img, a, b, (0, 0, 255), 4)
                    cv2.putText(img, f'{math.dist(p, q) * 100:.0f} cm', ((a[0] + b[0]) // 2 - 20, (a[1] + b[1]) // 2 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return img

    def jpeg(self, kind, span=6.0):
        """Picture for the page, drawn at most every RENDER_DT[kind] however many viewers ask (per zoom: span m)."""
        if self.standby:  # every view, map too: camera and LiDAR are off
            return STANDBY_JPG
        now = time.monotonic()
        t, jpg = self._jpg.get((kind, span), (0.0, None))
        if now - t >= RENDER_DT[kind] * (25 if self.standby else 1):  # map in standby: nothing moves, every 5 s
            with self.cv:  # one renderer at a time (a 2nd viewer waiting gets the fresh picture from the cache)
                t, jpg = self._jpg.get((kind, span), (0.0, None))
                if now - t >= RENDER_DT[kind] * (25 if self.standby else 1):
                    jpg = self.render(kind, span)
                    self._jpg[(kind, span)] = (time.monotonic(), jpg)
        return jpg

    def render(self, kind, span=6.0):
        """JPEG of the camera with a box on the target ('view'), the black/white mask ('mask') or the map ('map')."""
        if kind == 'raw':  # the camera as it is, no drawing: the PC's neural net (pc/detect.py) reads this
            f = self.frame
            return None if f is None else cv2.imencode('.jpg', f, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
        if kind == 'dmap':  # driving map: robot centred, heading up, live LiDAR points, red = too narrow
            s = self.scan
            pts = s and explore.scan_points(s.ranges, s.angle_min, s.angle_increment, LIDAR_YAW, LIDAR_X)
            img = self.pose and self.map.image_up(self.pose, self.trail.pts, self.route if self.returning else self.path if self.searching else (), pts, self.gaps(), px=DMAP_PX, span=span, back=DMAP_BACK)
            return img is not None and cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes() or None
        if kind == 'map':
            img = self.pose and self.map.image(self.pose, self.trail.pts, self.route if self.returning else self.path if self.searching else ())
            return img is not None and cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes() or None
        f, r, use_nn = self.frame, self.ranges, self.det_mode == 'nn'
        if f is None:
            return None
        if kind == 'drive':
            img = self.render_drive(f)
            self.beacon_band(img)
            return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
        if kind == 'mask':
            img = vision.mask(f, r) if r and not use_nn else f[:, :, 0] * 0
            if use_nn:
                cv2.putText(img, 'neural-net mode: no mask', (12, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        else:
            img, best = f.copy(), True
            t, _, dets = self.nnb
            for k, s, (x, y, w, h) in (dets if use_nn and time.monotonic() - t < 1.0 else []):
                if s >= 0.4:  # everything the net recognises, blue with its name
                    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 160, 0), 1)
                    cv2.putText(img, f'{nn.LABELS[k] if k < len(nn.LABELS) else k} {s:.0%}', (x + 2, y + 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 160, 0), 1)
            for _, _, (x, y, w, h), ok in (self.blobs(f) if self.calibrated else []):
                # red = target, orange = another match, grey = right colour, wrong shape (NN: right object, wrong colours)
                col, t = ((0, 0, 255), 2) if ok and best else ((0, 165, 255), 1) if ok else ((160, 160, 160), 1)
                best = best and not ok
                cv2.rectangle(img, (x, y), (x + w, y + h), col, t)
        self.beacon_band(img)
        return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    def on_opcode(self, m):
        now = time.monotonic()
        self.beacon[(m.opcode, m.sensor)] = now
        if m.sensor == IrOpcode.SENSOR_DIRECTIONAL_FRONT and self.pose:  # front receiver: the dock is straight ahead
            self.beacon_yaw = (self.pose[2], now)

    def dock_bearing(self):
        """Dock direction relative to straight ahead (rad, + = left) while the beam is heard; None = heard but direction
        unknown (only the omni receiver so far). Front receiver now: 0; else the heading it last heard it at (20 s)."""
        if self.heard(IrOpcode.SENSOR_DIRECTIONAL_FRONT):
            return 0.0
        if self.beacon_yaw and time.monotonic() - self.beacon_yaw[1] < 20 and self.pose:
            return explore.angle_diff(self.beacon_yaw[0], self.pose[2])
        return None

    def beacon_band(self, img):
        """Dark blue at the bottom of the video where the dock's IR comes from, for the driver: a segment under the dock
        (the front receiver's ~25 deg) when it is in view, a wedge at the left / right edge when it is off to that side,
        a thin full-width line when it is heard but the direction is not known yet (turn to find it)."""
        if not self.heard():
            return
        h, w = img.shape[:2]
        b, bh, col = self.dock_bearing(), max(6, h // 25), (110, 30, 0)
        if b is None:
            img[-max(2, bh // 3):] = col
            return
        f = (w / 2) / math.tan(HFOV / 2)
        if abs(b) < HFOV / 2:
            u, half = int(w / 2 - f * math.tan(b)), int(f * math.tan(math.radians(12)))
            img[-bh:, max(0, u - half):min(w, u + half)] = col
            return
        e = w // 6  # off to the side: wedge pointing that way
        pts = np.array([(0, h - 1), (e, h - 1), (e, h - 2 * bh)] if b > 0 else [(w - 1, h - 1), (w - 1 - e, h - 1), (w - 1 - e, h - 2 * bh)])
        cv2.fillPoly(img, [pts.astype(np.int32)], col)

    def heard(self, sensor=None, codes=None, within=0.6):
        """Dock beacon heard in the last `within` s (by `sensor`, one of `codes`)."""
        now = time.monotonic()
        return any(now - t < within and (sensor is None or k[1] == sensor) and (codes is None or k[0] in codes)
                   for k, t in list(self.beacon.items()))

    def stop_search(self, msg):
        self.searching, self.returning, self.status, self.seek, self.following = False, False, msg, False, False
        self.homing = False
        self.drive(0.0, 0.0)
        if self.run:  # stopped by itself (lifted, stuck, no data ...): the run stays open, Search carries on
            self.run_kind = 'stopped'
            self.save_run()

    def estop(self, active=None):
        """STOP button: end search, cancel dock/undock, zero velocity, ignore drive commands for 0.5 s.
        active: was it searching / returning (the web thread already cleared the flags, see do_GET)."""
        active = (self.searching or self.returning) if active is None else active
        self.searching, self.returning, self.status, self.seek, self.following = False, False, 'STOPPED', False, False
        self.homing = False
        self.stop_until = time.monotonic() + 0.5  # drop drive requests already in flight
        self.drive(0.0, 0.0)
        for g in self.goals:
            g.cancel_goal_async()
        self.goals, self.pending_start = [], None
        if self.run and active:
            self.end_run('STOP pressed')
        else:  # STOP while idle / charging: no automatic carry-on for this run (Search still carries on)
            self.auto_t, self.auto_off = None, self.run_info.get('name')

    def link_lost(self, now):
        """The page polls /api/info every 1 s; silence = no one can press STOP. Wi-Fi drops are common, so a search
        first stands still and carries on if the page is back within LINK_HOME; after that it goes home and docks
        (the run stays unfinished: Carry on later). Already heading home (return, Find dock): keeps going. Follow
        person: keeps following (it stops by itself after losing the person for FOLLOW_LOST)."""
        gone = now - self.seen
        if gone <= LINK_PAUSE or self.following or self.returning or self.seek:
            return False
        if gone > LINK_HOME:
            msg = f'no connection to the page for {LINK_HOME:.0f} s - going home to dock'
            if self.start_return(msg):
                self.run_kind = 'network'  # unfinished, not resumed by itself (only 'battery' is)
                self.save_run()
            else:
                self.stop_search('no connection to the page and no trail home - stopped')
            return True
        self.drive(0.0, 0.0)
        self.status = f'paused: lost the connection to the page - goes home to dock after {LINK_HOME:.0f} s'
        return True

    def search_step(self):
        with self.cv:
            if self.searching:
                self._search_step()
            elif self.returning:
                self._return_step()
            elif self.following:
                self.follow_step()
        if self.status != self._logged:  # journalctl -u tb4web (and the run's log.txt) show what the search did
            self._logged = self.status
            self.get_logger().info(self.status)
            if self.run:
                runs.log(self.run, self.status)
        if self.run and (self.searching or self.returning) and time.monotonic() - self.run_t > RUN_SAVE:
            self.save_run()

    def _return_step(self):
        """Drive the breadcrumb route home, then face the dock and hand over to the Create3 Dock action."""
        now = time.monotonic()
        if self.link_lost(now):
            return
        if self.scan is None or self.pose is None:
            return self.stop_search('no LiDAR/odometry data')
        if self.mode == 'backoff':
            if now < self.until:
                return self.drive(-0.05, 0.0)
            self.start_return('bumped - re-planned the way home')  # map now has the obstacle
        return self.return_step()

    def pick_crumb(self, now):
        """Point to point along the breadcrumbs: head for the crumb closest to the dock that is within REACH m and has
        a clear straight line on the map (jumps over loops and detours, re-checked every 0.5 s while driving).
        None clear: the next crumb after the nearest one (the robot drove that way, so it was passable)."""
        x, y = self.pose[:2]
        ok = [k for k in range(min(self.ck, len(self.crumbs) - 1) + 1) if self.cbans.get(k, 0) < now]
        if not ok:  # all blocked: try them all again
            self.cbans, ok = {}, list(range(min(self.ck, len(self.crumbs) - 1) + 1))
        w = self.map.nav_walls()
        k = next((k for k in ok if math.dist(self.crumbs[k], (x, y)) <= explore.Trail.REACH
                  and self.map.clear((x, y), self.crumbs[k], 2, w)), None)
        if k is None:
            n = min(ok, key=lambda k: math.dist(self.crumbs[k], (x, y)))
            prev = [i for i in ok if i < n]
            k = max(prev) if prev and math.dist(self.crumbs[n], (x, y)) < 0.3 else n
        self.ck = k
        self.route = self.crumbs[k::-1]

    def kept_seen(self):
        """The run's checked floor kept while homing, on the grid as it is now (it may have moved along: recenter)."""
        (i0, j0), (i1, j1) = self.kept[2], self.map.off
        return explore.shift(self.kept[0], i1 - i0, j1 - j0)

    def seek_home(self, msg):
        """Return ends with Find dock: the dock's IR beacon (or the Create3 seeing the dock) is where the dock really
        is - odometry drift can't move it. Same run; the floor counts as unchecked again so it can explore for the beam."""
        if self.kept is None:  # the run's checked floor + look-arounds: saved instead, back when the search carries on
            self.kept = (self.map.seen.copy(), list(self.spots), self.map.off)
        self.returning, self.searching, self.seek, self.homing = False, True, True, True  # homing: part of a return
        self.mode, self.path, self.goal, self.bans, self.spots = 'plan', [], None, {}, []
        self.seek_t, self.deaf_until, self.replan_t, self.prog = time.monotonic(), 0.0, 0.0, (time.monotonic(), self.pose[:2])
        self.map.seen[:] = False
        self.status = msg

    def return_step(self):
        """Home: drive to the last breadcrumb before the dock along route_known (the way it has driven, re-planned
        every 3 s so new obstacles and bumps are avoided), or crumb by crumb if the map has no way. The dock's beacon
        is ignored until then (heard from far away it pulled the robot off the crumbs). At the end: dock if the dock
        is there, else home on its beacon (seek_step)."""
        x, y, yaw = self.pose
        now = time.monotonic()
        if self.crumbs:
            if now >= self.kplan_t:  # the way it knows, re-planned every 3 s (pure Python: ~0.1-0.5 s on the Pi)
                self.kplan_t = now + 3.0
                self.kroute = self.map.route_known(self.pose, self.crumbs[0])
            if self.kroute is None and now >= self.pick_t:  # no route on the map: crumb by crumb, re-picked every 0.5 s
                self.pick_t = now + 0.5
                self.pick_crumb(now)
            if math.dist(self.pose[:2], self.prog[1]) > 0.3:
                self.prog = (now, self.pose[:2])
            elif now - self.prog[0] > 40:
                return self.seek_home('no way home found for 40 s - looking for the dock beacon instead')
            r = self.nav2_go(*self.crumbs[0], now)
            if r == 'arrived':
                self.crumbs, self.route = [], []
                return
            if r:
                self.status = f'returning with Nav2: {math.dist((x, y), self.crumbs[0]):.1f} m to go'
                return
            if self.kroute:
                while len(self.kroute) > 1 and math.dist(self.kroute[0], (x, y)) < 0.3:
                    self.kroute.pop(0)
                target, n, self.route = self.kroute[0], f'{math.dist((x, y), self.crumbs[0]):.1f} m to go', self.kroute
            else:
                target, n = self.crumbs[self.ck], f'{self.ck + 1} crumbs to go'
            r = self.go_to(*target, RETURN_V, 0.25)
            if r == 'arrived':
                self.blocked = None
                if self.kroute:
                    self.kroute.pop(0)
                    if not self.kroute:
                        self.crumbs, self.route = [], []
                elif self.ck == 0:
                    self.crumbs, self.route = [], []
                else:
                    self.ck, self.pick_t = self.ck - 1, 0.0
                return
            if r == 'blocked':
                self.blocked = self.blocked or now
                self.status = f'returning: way ahead blocked, looking for another ({n})'
                if now - self.blocked > 3.0:  # re-plan (the map has the obstacle now); crumbs: skip this one for 15 s
                    if not self.kroute:
                        self.cbans[self.ck] = now + 15.0
                    self.blocked, self.pick_t, self.kplan_t, self.kroute = None, 0.0, 0.0, None
                return
            self.blocked = None
            self.status = f'returning ({n})' if r == 'moving' else f'returning: turning ({n})'
            return
        if not self.dock_vis:  # last crumb, but the Create3 doesn't see the dock: odometry drifted - the beam leads now
            return self.seek_home('last breadcrumb reached, dock beacon heard - homing on it' if self.heard(within=1.0) else
                                  'back where the dock should be, but it is not here (odometry drift) - looking for its IR beacon')
        # last crumb reached: turn to the dock (trail start), then the Create3 Dock action takes over
        tx, ty = self.trail.pts[0]
        e = explore.angle_diff(math.atan2(ty - y, tx - x), yaw)
        if abs(e) > 0.1:
            self.status = 'returning: facing the dock'
            return self.drive(0.0, math.copysign(clamp(1.5 * abs(e), 0.2, 0.6), e))
        self.drive(0.0, 0.0)
        ok = self.act(self.dock_c, Dock.Goal())
        self.returning = False
        self.status = 'home - docking...' if ok else 'home, but the dock action is not available'

    def points(self):
        """Latest LiDAR returns in the robot frame (fwd, left), worked out once per scan."""
        s = self.scan
        if self._pts[0] is not s:
            self._pts = (s, explore.scan_points(s.ranges, s.angle_min, s.angle_increment, LIDAR_YAW, LIDAR_X, 3.0))
        return self._pts[1]

    def nav_points(self, soft=True):
        """What the steering avoids: LiDAR points + IR (bumper height: low things, legs) + padded legs and bump marks
        from the map (near_points), all in the robot frame."""
        fwd, left = self.points()
        f, l = [fwd], [left]
        for k, v in self.ir.items():
            a = IR_DIR.get(k)
            if a is not None and v >= IR_SLOW:  # same curve as the page: d = sqrt(10.9 / v) - 2 cm from the bumper
                d = BUMPER + max(0.0, math.sqrt(10.9 / v) - 0.02)
                f.append(np.array([d * math.cos(a)])); l.append(np.array([d * math.sin(a)]))
        if soft:
            mf, ml = self.map.near_points(self.pose)
            f.append(mf); l.append(ml)
        return np.concatenate(f), np.concatenate(l)

    def ir_view(self):
        """IR proximity -> (speed factor 0.25..1, turn push rad/s away from the closer side). Very close readings mark
        the spot on the map, so the planner avoids low things the LiDAR can't see."""
        slow, push = 1.0, 0.0
        for k, v in self.ir.items():
            a = IR_DIR.get(k)
            if a is None or v < IR_SLOW:
                continue
            f = min(1.0, (v - IR_SLOW) / (IR_FULL - IR_SLOW))
            if abs(a) < 0.7:  # sensors that look where it is going slow it down
                slow = min(slow, 1.0 - 0.75 * f)
            push -= math.copysign(0.4 * f * math.cos(a), a)
            if v >= IR_WALL and self.pose:
                self.map.mark_ahead((self.pose[0], self.pose[1], self.pose[2] + a), 0.25)
        return slow, clamp(push, -0.5, 0.5)

    def go_to(self, tx, ty, vmax, reach=0.2):
        """Drive toward (tx, ty) in odom: steer around what the live LiDAR sees (explore.steer), slow down near things
        (LiDAR + IR), curve while driving and only turn on the spot for big turns.
        'arrived' / 'moving' / 'turning' / 'blocked' (nothing open within 120 deg of the target direction)."""
        x, y, yaw = self.pose
        d = math.hypot(tx - x, ty - y)
        if d < reach:
            return 'arrived'
        want = explore.angle_diff(math.atan2(ty - y, tx - x), yaw)
        fwd, left = self.nav_points()
        prev = explore.angle_diff(self.steer_w, yaw) if self.steer_w is not None else None
        b = explore.steer(fwd, left, want, min(NEED, max(0.1, d - 0.17)), HALF_W, prev)
        if b is None:  # boxed in by the map's padded legs / bump marks: they are soft, steer on what LiDAR + IR see now
            fwd, left = self.nav_points(soft=False)
            b = explore.steer(fwd, left, want, min(NEED, max(0.1, d - 0.17)), HALF_W, prev)
        self.steer_w = None if b is None else yaw + b  # remembered in odom, so it holds while the robot turns
        if b is None:
            self.drive(0.0, 0.0)
            return 'blocked'
        if abs(b) > 0.8:  # big turn: on the spot (round robot)
            self.drive(0.0, math.copysign(clamp(1.2 * abs(b), 0.3, 0.6), b))
            return 'turning'
        slow, push = self.ir_view()
        room = explore.free_ahead(fwd, left, 0.0, HALF_W)  # straight ahead, where it is moving now
        v = vmax * math.cos(b) ** 2 * slow * clamp((room - 0.05) / 0.5, 0.0, 1.0) * clamp(d / 0.4, 0.4, 1.0)
        self.drive(v if room > 0.08 else 0.0, clamp(1.5 * b + push, -0.7, 0.7))
        return 'moving'

    def _search_step(self):
        """Target in view: drive to it. Otherwise coverage search (explore_step). Bumps/cliffs: back off, re-plan."""
        now = time.monotonic()
        if self.link_lost(now):
            return
        if (self.frame is None and not self.seek) or self.scan is None or self.pose is None:
            if now - self.search_t < 15.0:  # just woke up: LiDAR spinning up, first frames on the way
                self.status = 'searching: waiting for camera / LiDAR / odometry'
                return
            return self.stop_search('no camera/LiDAR/odometry data')
        if self.homing:
            pass  # already on the way home (a return homing on the beacon): the battery checks below would restart it
        elif self.battery is not None and self.battery < 15 and self.seek:  # breadcrumbs lead to the dock too: run over
            self.end_run('battery low - went home by the breadcrumbs')
            self.seek = False
            return self.start_return('battery low - returning to dock by the breadcrumbs') or self.stop_search('battery low - stopped')
        elif self.battery is not None and self.battery < 15:
            if self.start_return(f'battery low - returning to dock, carries on at {RESUME_AT} %'):
                self.run_kind = 'battery'
                return self.save_run()
            return self.stop_search('battery low - stopped')
        if self.mode == 'backoff':  # Create3 allows up to 10 cm of reverse; 1 s at 5 cm/s stays inside that
            if now < self.until:
                return self.drive(-0.05, 0.0)
            self.mode = 'plan'
            if self.path and self.goal and not self.seek:  # bumped on the way: same goal, new route around the bump
                self.mode, self.prog = 'go', (now, self.pose[:2])
                if not self.reroute(now, 'bumped'):
                    return  # unreachable now: banned, plans another
        if self.mode != 'spin' or now < self.hold_until or self.fast:  # turning frames are blurred: only still ones count (fast map: all)
            self.map.see(self.pose, HFOV)  # this frame's view counts as checked, 1 m (seek: shortcut, beam ~ camera reach)
        if self.seek:
            return self.seek_step(now)
        hit = next((b[:3] for b in self.blobs(self.frame) if b[3]), None)
        if hit is None:
            return self.explore_step(now)
        self.mode = 'track'
        err, area, box = hit
        self.turn = -1.0 if err > 0 else 1.0  # if lost, spin toward where it was last seen
        gap = self.target_gap(err, box)
        if gap <= TARGET_GAP or (gap == math.inf and area > self.tcfg['stop_size'] / 100):
            self.end_run('found it', True)
            return self.stop_search('found it' + (f' ({gap * 100:.0f} cm away)' if gap < math.inf else ''))
        # slow down over the last 40 cm so it stops close to TARGET_GAP (10 Hz loop, ~1 cm per step at the end)
        slow = clamp((gap - TARGET_GAP) / 0.4, 0.25, 1.0) if gap < math.inf else 1.0
        x = 0.15 * (1 - abs(err)) * slow if self.lidar(0.0, math.radians(20)) > SAFE_DIST else 0.0
        self.status = 'driving to target' + (f' ({gap * 100:.0f} cm)' if gap < math.inf else '')
        self.drive(x, clamp(-1.2 * err, -0.8, 0.8))

    def target_gap(self, err, box):
        """m from the bumper to the target, inf if unknown. LiDAR toward it (tall things), or the camera: the blob's
        bottom edge on the floor (level camera, CAM_Z up) - small balls sit below the LiDAR plane. Something not
        on the floor reads further than it is, never closer, so the smaller of the two is safe."""
        lidar = self.lidar(-err * HFOV / 2, math.radians(3)) + LIDAR_X  # LiDAR hit -> from the robot centre
        h, w = self.frame.shape[:2] if self.frame is not None else (250, 250)
        below = box[1] + box[3] - h / 2  # px under the horizon
        cam = (w / 2) / math.tan(HFOV / 2) * CAM_Z / below + CAM_X if below > 2 else math.inf
        return min(lidar, cam) - BUMPER

    def start_follow(self):
        self.follow_box, self.follow_seen, self.follow_t0 = None, 0.0, time.monotonic()
        self.follow_p, self.follow_path, self.follow_plan_t, self.follow_route_until = None, [], 0.0, 0.0
        self.follow_prog, self.follow_arrived = (time.monotonic(), self.pose[:2] if self.pose else (0.0, 0.0)), 0.0
        self.searching = self.returning = False
        self.mode, self.turn = 'follow', 1.0
        self.status = 'follow: looking for a person'
        self.following = True  # last: the ROS thread may run follow_step as soon as this is set

    def follow_step(self):
        """Follow person: the neural net's people (camera chip, else CPU); first the biggest, then the one nearest to
        where it was (no jumping to someone else across the picture). Turn to keep them centred, drive to stay
        FOLLOW_DIST away (LiDAR toward them; box height if the LiDAR misses), never closer than what is in between,
        IR slows it near things; closer than FOLLOW_DIST: stands still (never backs away from them). Lost: turn toward where they
        went; FOLLOW_LOST s: stop. Bumps: back off.
        Map (SLAM-corrected pose when pc/slam.sh runs): the person's spot is kept in map coordinates. Something
        between it and them (LiDAR shorter than the camera says, or not free straight ahead), a bump, or the person
        gone out of sight: it plans a route on the map to that spot and drives it around obstacles (follow_route),
        instead of waiting or pushing into the same chair again."""
        now = time.monotonic()
        if self.link_lost(now):
            return
        if self.battery is not None and self.battery < 15:
            self.following = False
            return self.start_return('battery low - stopped following, returning to dock') or self.stop_search('battery low - stopped following')
        if self.frame is None or self.scan is None or self.pose is None:
            if now - self.follow_t0 < 15.0:
                self.status = 'follow: waiting for camera / LiDAR / odometry'
                return
            return self.stop_search('no camera/LiDAR/odometry data')
        if self.mode == 'backoff':
            if now < self.until:
                return self.drive(-0.05, 0.0)
            self.mode, self.follow_route_until, self.follow_path = 'follow', now + 5.0, []  # bumped: go round on the map
        H, W = self.frame.shape[:2]
        t, _, dets = self.nnb
        people = [b for k, s, b in (dets if now - t < 1.0 else []) if k == PERSON and s >= 0.45]
        near = self.follow_box and now - self.follow_seen < 1.0  # just seen: stay with the same person
        if near and people:
            lx = self.follow_box[0] + self.follow_box[2] / 2
            people = [b for b in people if abs(b[0] + b[2] / 2 - lx) < 0.35 * W]
        if not people:
            lost = now - self.follow_seen if self.follow_seen else now - self.follow_t0
            if self.follow_p and not self.follow_arrived and lost > 0.7:  # out of sight: drive to where they were
                r = self.follow_route(now, self.follow_p, 0.35)
                if r in ('arrived', 'stuck', 'none'):
                    self.follow_arrived = now
                else:
                    self.status = f'follow: going to where the person was last seen ({lost:.0f} s)'
                    return
            if not self.follow_seen and now - self.follow_t0 > 3 * FOLLOW_LOST:  # nobody in 30 s (and no page to STOP it)
                return self.stop_search(f'follow: no person seen in {3 * FOLLOW_LOST:.0f} s - stopped')
            if self.follow_seen and now - max(self.follow_seen, self.follow_arrived) > FOLLOW_LOST:
                return self.stop_search(f'follow: lost the person for {FOLLOW_LOST:.0f} s - stopped')
            self.status = 'follow: looking for the person' + (f' ({lost:.0f} s)' if self.follow_seen else '')
            return self.drive(0.0, 0.8 * self.turn if lost > 0.7 else 0.0)  # 10 s: more than a full turn
        if near:
            lx = self.follow_box[0] + self.follow_box[2] / 2
            x, y, w, h = min(people, key=lambda b: abs(b[0] + b[2] / 2 - lx))
        else:
            x, y, w, h = max(people, key=lambda b: b[2] * b[3])
        self.follow_box, self.follow_seen = (x, y, w, h), now
        err = (x + w / 2) / W * 2 - 1
        self.turn = -1.0 if err > 0 else 1.0  # if lost, turn toward where they were going
        self.follow_arrived = 0.0
        bearing = -err * HFOV / 2
        dist = self.lidar(bearing, math.radians(4))  # legs are at LiDAR height
        foot = y + h - H / 2  # feet on the floor, below the level camera: distance from how far below the middle
        cam = (H / 2) / math.tan(HFOV / 2) * CAM_Z / foot - CAM_X if y + h < H - 2 and foot > 3 else math.inf
        # LiDAR shorter than the feet say: something in front of them (a chair hiding the legs moves the box bottom up,
        # so it reads far: also 'hidden', which is right)
        hidden = math.isfinite(cam) and (not math.isfinite(dist) or cam > dist + 0.6)
        if hidden or not math.isfinite(dist):
            dist = cam
        fwd, left = self.points()
        room = explore.free_ahead(fwd, left, 0.0, HALF_W)  # anything in the way, the person included
        if math.isfinite(dist):
            px, py, yaw = self.pose
            self.follow_p = (px + (dist + 0.15) * math.cos(yaw + bearing), py + (dist + 0.15) * math.sin(yaw + bearing))
        blocked = hidden
        if math.isfinite(dist) and not blocked and dist > FOLLOW_DIST + 0.1:  # map line to just short of them, robot wide
            px, py, yaw = self.pose  # (not the view ahead: that changes as it turns, and it would flip-flop)
            t = dist - 0.5
            blocked = not self.map.path_clear(self.pose, [(px + t * math.cos(yaw + bearing), py + t * math.sin(yaw + bearing))])
        if self.follow_p and math.isfinite(dist) and dist > FOLLOW_DIST + 0.1 and (blocked or now < self.follow_route_until):
            r = self.follow_route(now, self.follow_p, FOLLOW_DIST)
            if r not in ('arrived', 'none', 'stuck'):
                self.status = f'following the person - going around ({dist:.1f} m)'
                return
        self.follow_path = []
        slow, push = self.ir_view()
        v = 0.0
        if math.isfinite(dist) and dist > FOLLOW_DIST + 0.1:
            v = clamp(0.6 * (dist - FOLLOW_DIST), 0.0, FOLLOW_V) * slow * clamp((room - FOLLOW_DIST + 0.3) / 0.5, 0.0, 1.0)
        v *= clamp(1.0 - abs(err), 0.3, 1.0)  # turn first when they are at the edge of the picture
        self.drive(v, clamp(-1.5 * err + push, -0.9, 0.9))
        self.status = 'following the person' + (f' ({dist:.1f} m)' if math.isfinite(dist) else '')

    def follow_route(self, now, goal, reach):
        """Follow person on the map: route to goal (x, y), re-planned every second (the person moves, the map
        changes), driven with go_to. 'arrived' within reach, 'none' if the map has no way there, 'stuck' after 8 s
        without 0.3 m of progress, else 'moving'."""
        x, y, _ = self.pose
        if math.dist((x, y), goal) < reach:
            self.follow_path = []
            return 'arrived'
        if not self.follow_path or now > self.follow_plan_t:
            if not self.follow_path:  # new route: progress counts from now
                self.follow_prog = (now, (x, y))
            self.follow_path = self.map.route_to(self.pose, goal) or self.map.route_near(self.pose, goal) or []
            self.follow_plan_t = now + 1.0
            if not self.follow_path:
                return 'none'
        if math.dist((x, y), self.follow_prog[1]) > 0.3:
            self.follow_prog = (now, (x, y))
        elif now - self.follow_prog[0] > 8.0:
            self.follow_path, self.follow_prog = [], (now, (x, y))
            return 'stuck'
        while len(self.follow_path) > 1 and math.dist(self.follow_path[0], (x, y)) < 0.3:
            self.follow_path.pop(0)
        if self.go_to(*self.follow_path[0], FOLLOW_V, 0.2) == 'arrived':
            self.follow_path.pop(0)
        return 'moving'

    def seek_step(self, now):
        """Find dock: explore until the omni IR receiver hears the dock's beam, turn until the front receiver hears it
        (= dock straight ahead), plan a route on the map to just before the first wall along that line (the dock, or
        the wall it stands at) and drive it (go_to: around what the LiDAR/IR see), re-aiming every 2 s while the
        front receiver hears it. Close (force field, or the base reports the dock visible) and facing it: the
        Create3 Dock action takes over. Beam lost 8 s, 20 s of turning, or 15 s without progress: explore on."""
        x, y, yaw = self.pose
        front = self.heard(IrOpcode.SENSOR_DIRECTIONAL_FRONT)
        close = self.heard(codes={IrOpcode.CODE_IR_FORCE_FIELD, IrOpcode.CODE_IR_BUOY_GREEN + 1,
                                  IrOpcode.CODE_IR_BUOY_RED + 1, IrOpcode.CODE_IR_BUOY_BOTH + 1})  # +1 = with force field
        if front and (close or self.dock_vis):
            self.drive(0.0, 0.0)
            ok = self.act(self.dock_c, Dock.Goal())
            if not self.homing:  # a return's homing: the run stays as the return left it (battery: carries on at 80 %)
                self.end_run('found the dock', True)
            self.searching, self.seek, self.homing = False, False, False
            self.status = 'dock found - docking...' if ok else 'dock found, but the dock action is not available'
            return
        homing = self.mode in ('beam', 'aim')
        if now < self.deaf_until or not self.heard(within=8.0 if homing else 0.6):
            if homing:
                self.mode, self.path = 'plan', []
            return self.explore_step(now)
        if not homing:
            self.mode, self.seek_t, self.path, self.prog = 'beam', now, [], (now, (x, y))
        if front:
            self.seek_t = now
            if self.mode != 'aim' or now > self.replan_t:
                walls, t = self.map.walls(), 0.3
                while t < 2.5 and (c := self.map.cell(x + t * math.cos(yaw), y + t * math.sin(yaw))) and not walls[c]:
                    t += 0.05
                t = max(0.0, t - 0.45)  # stop short: Dock works from up to ~1.5 m
                p = self.map.route_to(self.pose, (x + t * math.cos(yaw), y + t * math.sin(yaw)))
                if p:
                    self.path, self.mode, self.replan_t = p, 'aim', now + 2.0
        if math.dist((x, y), self.prog[1]) > 0.3:
            self.prog = (now, (x, y))
        elif now - self.prog[0] > 15.0:  # going nowhere (beam through a gap it can't drive): look elsewhere for 30 s
            self.deaf_until, self.mode, self.path = now + 30.0, 'plan', []
            return self.explore_step(now)
        if self.mode == 'aim' and self.path:
            while len(self.path) > 1 and math.dist(self.path[0], (x, y)) < 0.3:
                self.path.pop(0)
            r = self.go_to(*self.path[0], SEARCH_V, 0.2)
            if r == 'arrived':
                self.path.pop(0)
            self.status = 'dock beam ahead - driving to it' + (' (way blocked)' if r == 'blocked' else '')
            return
        self.mode = 'beam'  # route done or none: turn until the front receiver hears it again
        if now - self.seek_t > 20.0:
            self.deaf_until, self.mode = now + 30.0, 'plan'
            return self.explore_step(now)
        self.status = 'dock beam heard - turning to find it'
        b = self.dock_bearing()
        return self.drive(0.0, 0.4 * (math.copysign(1.0, b) if b else self.turn))  # toward where it was heard last

    def explore_step(self, now):
        """Coverage search: spin 360 at a spot (the camera checks all around), then plan a path to the reachable
        spot with the most floor the camera hasn't checked and drive it. Nothing left: return to the dock."""
        x, y, yaw = self.pose
        if self.mode == 'track':  # just lost the target: look around, turning toward where it was last seen
            self.mode, self.spun, self.last_yaw = 'spin', 0.0, yaw
        if self.mode == 'spin':
            self.spun += abs(explore.angle_diff(yaw, self.last_yaw))
            self.last_yaw = yaw
            if self.spun < 2 * math.pi:  # stop and look every half frame: each direction seen still, twice
                k = int(self.spun / LOOK_STEP)
                if k != self.stop_k:  # new step (or a new look-around: spun back to 0)
                    self.stop_k, self.hold_until = k, now + LOOK_HOLD
                n = math.ceil(2 * math.pi / LOOK_STEP)
                if self.fast:
                    self.status = 'searching (fast map): one quick turn'
                    return self.drive(0.0, FAST_TURN * self.turn)
                if now < self.hold_until:
                    self.status = f'searching: looking around ({k + 1}/{n}, holding still)'
                    return self.drive(0.0, 0.0)
                self.status = f'searching: looking around ({k + 1}/{n})'
                return self.drive(0.0, 0.5 * self.turn)
            self.spots.append((x, y))
            self.mode = 'plan'
            self.save_run()  # a look-around is the expensive part: never lose one
        if self.mode == 'plan':
            self.drive(0.0, 0.0)
            self.bans = {g: t for g, t in self.bans.items() if t > now}
            path, gain, goal = self.map.plan(self.pose, banned=list(self.bans))  # scores unchecked floor only
            if path is None and self.map.on_edge(self.pose):  # ~10 m from the start: the map ends, the search isn't over
                return self.stop_search('reached the edge of the map (about 10 m from the start) - drive it back and press Search to carry on')
            if path is None and self.homing:  # no beacon anywhere it can reach: stop here, no return <-> homing loop
                return self.stop_search('looked everywhere it can reach for the dock beacon, not heard - stopped, drive it to the dock')
            if path is None:
                msg = 'searched everywhere it can reach - not found'
                self.end_run(msg)
                return self.start_return(msg + ', returning to dock') or self.stop_search(msg)
            self.path, self.goal, self.mode, self.replan_t = path, goal, 'go', now + 2.0
            self.prog, self.blocked, self.reroutes = (now, (x, y)), None, 0
            self.status = f'searching: going to look at {gain:.1f} m\u00b2 not checked yet'
            return
        # go: drive to the chosen goal. The goal stays until it is reached (no switching on the way); the route only
        # changes when it is blocked: checked on the map every 1 s, or the local steering finds nothing open for 3 s.
        # Then a new route to the same goal; none -> goal banned for 60 s, plan a new one.
        if now > self.replan_t:
            self.replan_t = now + 1.0
            if not self.map.path_clear(self.pose, self.path):
                if not self.reroute(now, 'route blocked on the map'):
                    return
        if math.dist((x, y), self.prog[1]) > 0.3:
            self.prog = (now, (x, y))
        elif now - self.prog[0] > 15.0:
            self.prog = (now, (x, y))
            if not self.reroute(now, 'no progress'):
                return
        while len(self.path) > 1 and math.hypot(self.path[0][0] - x, self.path[0][1] - y) < 0.3:
            self.path.pop(0)
        r = self.nav2_go(*self.path[-1], now)
        if r is None:
            r = self.go_to(*self.path[0], SEARCH_V, 0.25)
        elif r == 'arrived':
            self.path = self.path[-1:]
        if r == 'arrived':
            self.path.pop(0)
            if not self.path:  # there: look around (the spot was picked for what it can see)
                self.mode, self.spun, self.last_yaw = 'spin', 0.0, yaw
                return self.drive(0.0, 0.0)
        elif r == 'blocked':
            self.blocked = self.blocked or now
            self.status = 'searching: way blocked, waiting a moment'
            if now - self.blocked > 3.0:
                self.blocked = None
                self.reroute(now, 'blocked')
        else:
            self.blocked = None
            self.status = 'searching: driving with Nav2' if self.nav2_goal else f'searching: driving ({len(self.path)} waypoints left)'

    def reroute(self, now, why):
        """New route to the same goal. Unreachable, or the 3rd re-route for this goal: ban it, plan another.
        False if the goal was given up."""
        self.reroutes += 1
        p = self.map.route_to(self.pose, self.goal) if self.reroutes <= 3 else None
        if p is None:
            self.bans[self.goal], self.mode = now + 60.0, 'plan'
            self.drive(0.0, 0.0)
            self.get_logger().info(f'search: gave up on goal ({why})')
            return False
        self.path = p
        self.get_logger().info(f'search: new route to the same goal ({why})')
        return True

    def drive(self, x, z, free_reverse=False):
        """Publish a velocity. No cliff sensors at the back: reversing stops after REVERSE_MAX m unless the robot has
        driven forward since, or free_reverse (manual driving with the drive page open). Our own command (STOP, a bump,
        a look-around, the drive page) takes the wheel back from Nav2."""
        if self.nav2_goal is not None:
            self.nav2_cancel()
        if x > 0:
            self.rev_from = None
        elif x < 0 and self.pose:
            self.rev_from = self.rev_from or self.pose[:2]
            if not free_reverse and math.dist(self.pose[:2], self.rev_from) >= REVERSE_MAX:
                x = 0.0
                self.status = f'reverse limit ({REVERSE_MAX * 100:.0f} cm) - drive forward, or use Drive mode to back up further'
        m = TwistStamped()
        m.header.stamp = self.get_clock().now().to_msg()
        m.twist.linear.x, m.twist.angular.z = x, z
        self.pub.publish(m)
        self.last, self.moving = time.monotonic(), (x != 0 or z != 0)

    def nav2_go(self, gx, gy, now):
        """Drive to (gx, gy) with Nav2 on the PC: its planner + controller on the SLAM map. None = not here (no PC /
        SLAM / nav2_msgs, or it failed in the last NAV2_OFF s): the caller drives itself, as without the PC.
        Else 'moving' / 'arrived'. Only goals go to Nav2; look-arounds, homing, docking and follow stay ours."""
        if self.nav2 is None or not self.slam_on or now < self.nav2_off or not self.nav2.server_is_ready():
            return None
        if self.nav2_goal is not None and math.dist(self.pose[:2], self.nav2_prog[1]) > 0.3:
            self.nav2_prog = (now, self.pose[:2])
        if self.nav2_goal is not None and self.nav2_state == 'moving' and now - self.nav2_prog[0] > NAV2_STALL:
            self.nav2_state = 'failed'  # it keeps retrying (recoveries) while the robot stands still
        if self.nav2_state == 'failed':
            self.get_logger().warn(f'Nav2 failed a goal - driving myself for {NAV2_OFF:.0f} s')
            self.nav2_cancel()
            self.nav2_off = now + NAV2_OFF
            return None
        if self.nav2_state == 'arrived' and self.nav2_goal and math.dist(self.nav2_goal, (gx, gy)) <= 0.3:
            return 'arrived'
        if self.nav2_goal is None or math.dist(self.nav2_goal, (gx, gy)) > 0.3:
            self.nav2_cancel()
            x, y, yaw = self.pose
            # our pose is C0^-1 * (SLAM map pose): Nav2 wants the goal in SLAM's map frame
            mx, my, myaw = compose(self.slam_c0, (gx, gy, math.atan2(gy - y, gx - x)))
            g = NavigateToPose.Goal()
            g.pose.header.frame_id = 'map'
            g.pose.header.stamp = self.get_clock().now().to_msg()
            g.pose.pose.position.x, g.pose.pose.position.y = mx, my
            g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(myaw / 2), math.cos(myaw / 2)
            self.nav2_goal, self.nav2_state, k = (gx, gy), 'moving', self.nav2_k
            self.nav2_prog = (now, self.pose[:2])
            self.moving = False  # Nav2 drives now: the watchdog must not stop it (that would cancel the goal)
            self.nav2.send_goal_async(g).add_done_callback(lambda f: self._nav2_sent(f, k))
        return 'moving'

    def _nav2_sent(self, f, k):
        h = f.result()
        if k != self.nav2_k:  # replaced or cancelled while it was on the way
            return h.accepted and h.cancel_goal_async()
        if not h.accepted:
            self.nav2_state = 'failed'
            return
        self.nav2_h = h
        h.get_result_async().add_done_callback(lambda r: self._nav2_done(r, k))

    def _nav2_done(self, r, k):
        if k == self.nav2_k:
            self.nav2_state, self.nav2_h = ('arrived' if r.result().status == GoalStatus.STATUS_SUCCEEDED else 'failed'), None

    def nav2_cancel(self):
        if self.nav2_h is not None:
            self.nav2_h.cancel_goal_async()
        self.nav2_goal, self.nav2_state, self.nav2_h, self.nav2_k = None, None, None, self.nav2_k + 1

    def pub_state(self):
        """1/s for the PC: what the robot is doing (pc/record.py records a bag while it searches, returns or follows)."""
        what = 'homing' if self.homing else 'searching' if self.searching else 'returning' if self.returning else \
            'following' if self.following else ''
        self.state_pub.publish(String(data=json.dumps({'active': bool(what), 'what': what, 'status': self.status,
                                                       'run': (self.run_info or {}).get('name') if self.run else None})))

    def watchdog(self):
        if self.moving and time.monotonic() - self.last > 0.4:
            self.drive(0.0, 0.0)
        if self.nav2_cmd_t and time.monotonic() - self.nav2_cmd_t > 0.5:
            self.nav2_cmd_t = 0.0
            self.pub.publish(TwistStamped())

    def on_nav2_cmd(self, m):
        if self.nav2_goal is not None:
            self.pub.publish(m)
            self.nav2_cmd_t = time.monotonic()

    def act(self, client, goal):
        if not client.server_is_ready():  # runs on the ROS thread: never block it waiting
            return False
        client.send_goal_async(goal).add_done_callback(lambda f: self.goals.append(f.result()))
        return True

bot = None


def compose(a, b):
    """2D poses (x, y, yaw): a then b (b given in a's frame)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], math.atan2(math.sin(a[2] + b[2]), math.cos(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return -c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]


def box_q(q):
    """Calibration box from ?bx=&by=&bs= (centre x, y and size, fractions of the picture), kept inside the picture."""
    try:
        cx, cy, s = (float(q[k][0]) for k in ('bx', 'by', 'bs'))
    except (KeyError, ValueError):
        return 0.5, 0.5, vision.BOX
    if not all(map(math.isfinite, (cx, cy, s))):
        return 0.5, 0.5, vision.BOX
    s = clamp(s, 0.05, 0.8)
    return clamp(cx, s / 2, 1 - s / 2), clamp(cy, s / 2, 1 - s / 2), s


def pi_power():
    """Raspberry Pi supply: 'ok' / 'undervoltage now' / 'undervoltage since boot' (firmware flags), None if unknown.
    Undervoltage is what reboots / crashes a Pi when the motors pull hard on a low battery."""
    try:
        with open('/sys/devices/platform/soc/soc:firmware/get_throttled') as f:
            t = int(f.read().strip(), 16)
    except (OSError, ValueError):
        return None
    return 'undervoltage now' if t & 0x1 else 'undervoltage since boot' if t & 0x10000 else \
        'throttled since boot' if t & 0x40000 else 'ok'


def cpu_governor(g):
    """Pi CPU clock policy: 'powersave' (600 MHz) in standby, 'ondemand' otherwise. Needs the root helper
    /usr/local/bin/tb4-cpufreq + a sudoers line (README); without them it just logs and carries on."""
    try:
        subprocess.run(['sudo', '-n', '/usr/local/bin/tb4-cpufreq', g], timeout=3, check=True, capture_output=True)
    except Exception as e:
        print(f'cpu governor {g}: {e}', flush=True)
def _arc_text(mask, text, c, r, top, scale, th):
    """Draw text along a circle (radius r around c) into mask: top=True reads left to right over the top with the
    letters' tops outward, top=False along the bottom with the tops inward (both upright to read)."""
    f = cv2.FONT_HERSHEY_DUPLEX
    ws = [cv2.getTextSize(ch, f, scale, th)[0][0] + 6 * scale for ch in text]
    span, cum = sum(ws) / r, 0.0
    for ch, w in zip(text, ws):
        a = (-math.pi / 2 - span / 2 + (cum + w / 2) / r) if top else (math.pi / 2 + span / 2 - (cum + w / 2) / r)
        cum += w
        if ch == ' ':
            continue
        n = int(60 * scale)
        tile = np.zeros((n, n), np.uint8)
        (tw, tht), _ = cv2.getTextSize(ch, f, scale, th)
        cv2.putText(tile, ch, ((n - tw) // 2, (n + tht) // 2), f, scale, 255, th, cv2.LINE_AA)
        rot = -(math.degrees(a) + 90) if top else 90 - math.degrees(a)
        tile = cv2.warpAffine(tile, cv2.getRotationMatrix2D((n / 2, n / 2), rot, 1.0), (n, n))
        x, y = int(c + r * math.cos(a) - n / 2), int(c + r * math.sin(a) - n / 2)
        np.maximum(mask[y:y + n, x:x + n], tile, out=mask[y:y + n, x:x + n])


def _standby_jpg():
    """Shown instead of every view while in standby: a badge - FEEIT-blue ring, STANDBY along the inside top,
    ASI - SKUNK WORKS along the bottom (darker blue), grb.png (coat of arms of North Macedonia, Wikimedia Commons,
    public domain; dark -> FEEIT blue, light -> white) in the middle. Drawn at 3x and shrunk (smooth edges). Logo missing or unreadable: badge without it."""
    S, c = 750, 375
    blue, dark = np.array((157, 98, 52), np.float32), np.array((112, 66, 30), np.float32)  # BGR #34629d (FEEIT logo), darker
    img = np.full((S, S, 3), 24, np.float32)
    logo = cv2.imread(os.path.join(DIR, 'grb.png'), cv2.IMREAD_UNCHANGED)
    if logo is not None and logo.ndim == 3 and logo.shape[2] == 4:
        n = 330  # clear of the arc texts
        logo = cv2.resize(logo, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
        g, a = (logo[..., :3].mean(axis=2, keepdims=True) / 255) ** 2, logo[..., 3:] / 255  # squared: its light colours keep some blue
        y0, x0 = c - n // 2 - 12, c - n // 2
        img[y0:y0 + n, x0:x0 + n] = (blue + (255 - blue) * g) * a + img[y0:y0 + n, x0:x0 + n] * (1 - a)
    ring = np.zeros((S, S), np.uint8)
    cv2.circle(ring, (c, c), 350, 255, 20, cv2.LINE_AA)
    top, bottom = np.zeros((S, S), np.uint8), np.zeros((S, S), np.uint8)
    _arc_text(top, 'STANDBY', c, 296, True, 2.0, 5)
    _arc_text(bottom, 'ASI - SKUNK WORKS', c, 296, False, 1.6, 4)
    for m, col in ((ring, blue), (top, blue), (bottom, dark)):
        k = m[..., None] / 255
        img = col * k + img * (1 - k)
    img = cv2.resize(img.astype(np.uint8), (250, 250), interpolation=cv2.INTER_AREA)
    return cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


STANDBY_JPG = _standby_jpg()

# page actions that count as using the robot: they wake it from standby / keep it awake. Just watching doesn't
# shortcut: test only. Anthem "Denes nad Makedonija" melody (voice line of the score: cantorion.org/music/3833, CC BY-SA,
# typeset by J. Schoone) for the Create 3 buzzer. [MIDI note, beats]; 0 = rest; ties joined. Bb major, 2/4, quarter = 88
ANTHEM = [[0, 1], [65, 1], [70, 1], [65, 1], [62, 1.5], [62, .5], [65, .75], [65, .25], [63, .5], [62, .5],
          [62, 1], [60, 3], [69, 1.5], [70, .5], [72, .5], [70, .5], [69, .5], [67, .5],
          [65, 1], [67, 1], [65, 1], [63, 1], [62, 3], [69, .75], [70, .25], [72, 1], [70, 1], [69, 1], [67, 1],
          [67, 1], [65, 2], [65, 1], [70, 1], [65, 1], [70, 1], [72, 1],
          [74, 3], [72, .75], [74, .25], [75, 1], [74, 1], [72, 1], [70, 1], [72, .75], [70, .25], [69, 2], [67, .75], [65, .25],
          [69, 1], [67, 1], [65, 1], [69, 1], [70, 3], [0, 1]]

# The Internationale (music: Pierre De Geyter, 1888; public domain): the score on fr.wikipedia.org "L'Internationale"
# (LilyPond, CC BY-SA), 2/4. [MIDI note, beats]; 0 = rest; ties joined
INTERNATIONALE = [[0, .5], [67, .5], [72, 1.5], [71, .5], [74, .5], [72, .5], [67, .5], [64, .5], [69, 2], [65, 1.5], [69, .5],
                  [74, 1.5], [72, .5], [71, .5], [69, .5], [67, .5], [65, .5], [64, 3], [0, .5], [67, .5], [72, 1.5], [71, .5],
                  [74, .5], [72, .5], [67, .5], [64, .5], [69, 2], [65, 1], [74, .5], [72, .5], [71, 1.5], [74, .5], [77, 1.5],
                  [71, .5], [72, 2.5], [0, .5], [76, .5], [74, .5], [71, 2], [69, .5], [71, .5], [72, .5], [69, .5], [71, 2],
                  [67, 1], [66, .5], [67, .5], [69, 1], [69, .5], [69, .5], [74, 1.5], [72, .5], [71, 3], [0, .5], [74, .5],
                  [74, 1.5], [71, .5], [67, .5], [67, .5], [66, .5], [67, .5], [76, 2], [72, .5], [69, .5], [71, .5], [72, .5],
                  [71, 1], [74, 1], [72, 1], [69, 1], [67, 2.5], [0, .5], [76, .5], [74, .5], [72, 2], [67, 1.5], [64, .5],
                  [69, 2], [65, 1], [74, .5], [72, .5], [71, 2], [69, 1.5], [67, .5], [67, 2.5], [0, .5], [67, 1], [76, 2],
                  [74, 1], [67, 1], [72, 2], [71, 1.5], [71, .5], [69, 1.5], [68, .5], [69, 1], [74, 1], [74, 2.5], [0, .5],
                  [76, .5], [74, .5], [72, 2], [67, 1.5], [64, .5], [69, 2], [65, 1], [74, .5], [72, .5], [71, 2], [69, 1.5],
                  [67, .5], [76, 2.5], [0, .5], [76, 1], [79, 2], [77, 1], [76, 1], [74, .5], [73, .5], [74, .5], [76, .5],
                  [77, 1.5], [77, .5], [76, 1.5], [76, .5], [74, 1.5], [74, .5], [72, 3], [0, 1]]

def songs():
    """name -> (notes, bpm, times): the anthem (3 verses), the Internationale, plus your own in songs.json next to server.py:
    {"name": {"bpm": 120, "times": 1, "notes": [[MIDI note, beats], ...]}}  (60 = middle C, 0 = rest). Read on each use."""
    s = {'Химна': (ANTHEM, 88, 3), 'Интернационала': (INTERNATIONALE, 100, 1)}
    try:
        for k, v in json.load(open(os.path.join(DIR, 'songs.json'), encoding='utf-8')).items():
            s[k] = (v['notes'], v.get('bpm', 120), v.get('times', 1))
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f'songs.json not used: {e!r}')
    return s

def song_notes(name='Химна'):
    """[(Hz, seconds)] for the Create 3 buzzer; a short rest ends each note, so repeats are heard as two."""
    notes, bpm, times = songs()[name]
    out, beat = [], 60 / bpm
    for n, b in list(notes) * times:
        d = b * beat
        out += [(round(440 * 2 ** ((n - 69) / 12)), d * 0.9), (0, d * 0.1)] if n else [(0, d)]
    return out

WAKES = {'/api/wake', '/api/drive', '/api/capture', '/api/reset', '/api/search', '/api/seek', '/api/follow', '/api/home', '/api/undock', '/api/dock',
         '/api/mode', '/api/target', '/api/set'}

# answered on the web thread: they only read (pictures are drawn there so the ROS thread never waits for JPEG work)
READ_ONLY = {'/', '/drive', '/robot.svg', '/api/classes', '/api/info', '/api/sensors', '/api/settings', '/api/targets', '/api/frame'}

class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'  # keep-alive: no new TCP connection per request (every reply has Content-Length)
    disable_nagle_algorithm = True  # headers + body go out at once (Nagle held each keep-alive reply ~40 ms)
    held = None  # route() on the ROS thread puts its reply here; the web thread sends it. False = drop it
    def log_message(self, *a): pass
    def do_GET(self):
        u = urlparse(self.path); q = parse_qs(u.query)
        try:
            if u.path in READ_ONLY:
                return self.route(u, q)
            if u.path == '/api/songs':
                return self.reply(200, json.dumps(list(songs())), 'application/json')
            if u.path == '/api/song':  # ?name=&play=1|0. Here, not on the ROS thread (publish is thread-safe); 0 = a rest overwrites it
                play = q.get('play', ['1'])[0] == '1'
                try:
                    notes = song_notes(q.get('name', ['Химна'])[0]) if play else [(0, 0.05)]
                except KeyError:
                    return self.reply(404, 'no such song')
                bot.audio.publish(AudioNoteVector(append=False, notes=[
                    AudioNote(frequency=f, max_runtime=Duration(sec=int(d), nanosec=int(d % 1 * 1e9))) for f, d in notes]))
                return self.reply(200, f'song: playing on the robot buzzer ({sum(d for _, d in notes):.0f} s)' if play else 'song stopped')
            if u.path == '/api/capture':  # slow (neural net; model loads on first use): here, not on the ROS thread
                try:
                    bot.call(bot.wake)
                except TimeoutError as e:
                    return self.reply(503, f'robot busy, try again ({e})')
                bot.status = bot.capture(box_q(q))
                return self.reply(200, bot.status)
        except (ValueError, KeyError, IndexError) as e:
            return self.reply(400, f'bad request: {e}')
        if u.path == '/api/stop':  # at once, even if the ROS thread is busy: zero speed (publish is thread-safe) and
            # no more search driving; the rest (run end, goals) follows on the ROS thread and is never dropped
            active = bot.searching or bot.returning or bot.following
            bot.searching = bot.returning = bot.following = False
            bot.stop_until = time.monotonic() + 0.5
            bot.pub.publish(TwistStamped())
            try:
                bot.call(lambda: bot.estop(active), keep=True)
                return self.reply(200, 'STOPPED')
            except TimeoutError:
                return self.reply(200, 'STOPPED (robot busy: the rest follows)')
        self.held = []
        try:
            bot.call(lambda: self.route(u, q))
        except TimeoutError as e:
            self.held, self.close_connection = False, True  # a late route() must not write into this connection
            return self.send(503, f'robot busy, try again ({e})')
        except (ValueError, KeyError, IndexError) as e:
            self.held = None
            return self.reply(400, f'bad request: {e}')
        held, self.held = self.held, None
        if held:
            self.reply(*held)
    def reply(self, code, body, ctype='text/plain'):
        if self.held is not None:
            return self.held is not False and self.held.extend((code, body, ctype))
        self.send(code, body, ctype)
    def send(self, code, body, ctype='text/plain'):
        b = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(b)))
        self.send_header('Cache-Control', 'no-store')
        if self.close_connection:
            self.send_header('Connection', 'close')  # the client opens a fresh connection for its next request
        try:
            self.end_headers()
            self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError):  # browser left mid-reply (reload, tab closed): not an error
            self.close_connection = True

    def route(self, u, q):
        if u.path in WAKES:
            bot.wake()
        if u.path == '/api/wake':
            return self.reply(200, bot.status)
        if u.path == '/robot.svg':  # robot sticker in the middle of the drive map
            with open(os.path.join(DIR, 'robot.svg'), 'rb') as f:
                return self.reply(200, f.read(), 'image/svg+xml')
        if u.path in ('/', '/drive'):  # /drive = same page, big drive layout
            with open(os.path.join(DIR, 'index.html'), 'rb') as f:
                return self.reply(200, f.read(), 'text/html; charset=utf-8')
        if u.path == '/api/drive':
            x, z = float(q.get('x', ['0'])[0]), float(q.get('z', ['0'])[0])
            if not (math.isfinite(x) and math.isfinite(z)):  # clamp(nan) would be full speed
                raise ValueError('x and z must be numbers')
            x, z = clamp(x, -0.1, 0.3), clamp(z, -1.0, 1.0)
            if time.monotonic() < bot.stop_until:
                return self.reply(200, 'stopped')
            free = time.monotonic() - bot.drive_seen < 1.0 or q.get('free') == ['1']  # drive page open / calibrating
            bot.searching = bot.following = False; bot.drive(x, z, free_reverse=free)
            return self.reply(200, 'ok')
        if u.path == '/api/info':
            bot.seen = time.monotonic()
            watts, eta = bot.battery_eta()
            return self.reply(200, json.dumps({'docked': bot.docked, 'battery': bot.battery, 'charging': bot.charging, 'status': bot.status,
                                               'watts': watts, 'eta_min': eta,
                                               'shots': len(bot.samples), 'calibrated': bot.calibrated,
                                               'mode': bot.det_mode, 'name': bot.names.get(bot.det_mode), 'nn_ok': nn.ok, 'nn_src': bot.nn_src,
                                               'learned': nn.name(bot.nnt) if bot.nnt else None,
                                               'light': {'bright': round(bot.light.bright or 0), 'k': round(bot.light_k, 2),
                                                         'ref': (bot.cfg or {}).get('ref_v'), 'gain': [round(float(g), 2) for g in bot.light.gain]},
                                               'searching': bot.searching, 'following': bot.following, 'seek': bot.seek and bot.searching, 'beacon': bot.heard(), 'returning': bot.returning, 'standby': bot.standby,
                                               'crumbs': len(bot.trail.pts), 'run': bot.run_info,
                                               'bat': bot.battery_health(), 'version': VERSION, 'lidar_hz': round(bot.lidar_hz, 1),
                                               'lidar_on': time.monotonic() - bot.scan_t < 0.5,
                                               'slam': bot.slam_on, 'pc_req': bot.pc_req if time.time() - bot.pc_req < 60 else 0}), 'application/json')
        if u.path == '/api/sensors':  # drive page, ~5/s; also its heartbeat for unlimited reversing
            bot.drive_seen = time.monotonic()
            t, hz = bot.hz
            return self.reply(200, json.dumps({'ir': bot.ir, 'hazards': hz if time.monotonic() - t < 0.6 else [],
                                               'gaps': len(bot.gaps())}), 'application/json')
        if u.path == '/api/settings':
            return self.reply(200, json.dumps(bot.tcfg), 'application/json') if bot.calibrated else self.reply(409, 'calibrate first')
        if u.path == '/api/set':  # live; &save=1 also writes colors.json (sent when a slider is released)
            if not bot.calibrated:
                return self.reply(409, 'calibrate first')
            bot.set(q)
            if q.get('save') == ['1']:
                bot.save()
            return self.reply(200, json.dumps(bot.tcfg), 'application/json')
        if u.path == '/api/mode':
            m = q.get('m', [''])[0]
            if m not in ('color', 'nn') or (m == 'nn' and not nn.ok):
                return self.reply(409, 'neural-net model missing (models/)' if m == 'nn' else 'unknown mode')
            if bot.searching:
                return self.reply(409, 'stop the search first')
            bot.det_mode, bot.samples, bot.sdets = m, [], []
            bot.save()
            bot.status = ('neural-net' if m == 'nn' else 'colour') + ' mode' + (' - press Search' if bot.calibrated else ' - calibrate or load a saved target')
            return self.reply(200, bot.status)
        if u.path == '/api/targets':
            t = bot.targets()
            return self.reply(200, json.dumps({k: sorted(t[k], key=str.lower) for k in ('color', 'nn')}), 'application/json')
        if u.path == '/api/target':  # ?do=save&name=  |  ?do=load|delete&mode=&name=
            do, name, mode = (q.get(k, [''])[0] for k in ('do', 'name', 'mode'))
            name = name.strip()[:40]
            if not name:
                return self.reply(400, 'type a name first')
            if bot.searching:
                return self.reply(409, 'stop the search first')
            if do == 'save':
                if not bot.calibrated:
                    return self.reply(409, 'calibrate first')
                bot.save_target(name)
                bot.status = f'saved "{name}" ({"neural net" if bot.det_mode == "nn" else "colour"})'
                return self.reply(200, bot.status)
            if mode not in ('color', 'nn') or (mode == 'nn' and not nn.ok):
                return self.reply(400, 'bad mode')
            if do == 'load':
                if not bot.load_target(mode, name):
                    return self.reply(404, 'no such target')
                bot.status = f'loaded "{name}" - press Search'
                return self.reply(200, bot.status)
            if do == 'delete':
                t = bot.targets()
                t[mode].pop(name, None)
                bot.write_targets(t)
                if bot.names.get(mode) == name:
                    bot.names[mode] = None
                    bot.save()
                bot.status = f'deleted "{name}"'
                return self.reply(200, bot.status)
            return self.reply(400, 'do = save, load or delete')
        if u.path == '/api/capture':
            bot.status = bot.capture(box_q(q)); return self.reply(200, bot.status)
        if u.path == '/api/sensreset':
            bot.reset_sensors(); return self.reply(200, bot.status)
        if u.path == '/api/reset':
            bot.samples, bot.sdets, bot.status = [], [], 'shots cleared'; return self.reply(200, bot.status)
        if u.path == '/api/search':
            if not bot.calibrated:
                return self.reply(409, 'calibrate first')
            if bot.docked:
                return self.reply(409, 'undock first')
            if bot.pose is None:
                return self.reply(409, 'no odometry yet')
            bot.start_search(new=q.get('new') == ['1'], fast=q.get('fast') == ['1'])  # ?new=1: new run; ?fast=1: Fast map
            return self.reply(200, bot.status)
        if u.path == '/api/pcstart':  # Start on PC: pc/helper.py on the PC sees pc_req in /api/info and asks its user
            bot.pc_req = time.time()
            return self.reply(200, 'asked the PC - answer the question on its screen (pc/helper.sh install, once, on the PC)')
        if u.path == '/api/follow':  # follow person (neural net on the camera chip, else the CPU)
            if bot.docked:
                return self.reply(409, 'undock first')
            if bot.nn_src == 'cpu' and not nn.ok:
                return self.reply(409, 'no neural net (camera chip not set up, models/ missing)')
            bot.start_follow()
            return self.reply(200, bot.status)
        if u.path == '/api/nnclass':  # neural-net target picked from the 80 classes YOLO knows: no calibration
            k = int(q.get('k', ['-1'])[0])
            if k not in nn.COCO80:
                raise ValueError('unknown class')
            if bot.searching:
                return self.reply(409, 'stop the search first')
            bot.det_mode, bot.samples, bot.sdets = 'nn', [], []
            bot.nnt = {'cls': [k], 'hist': None, 'cfg': {**nn.DEFAULTS, **((bot.nnt or {}).get('cfg') or {})}}
            bot.names['nn'] = f'any {nn.LABELS[k]}'
            bot.save()
            bot.status = f'looking for: any {nn.LABELS[k]} - press Search'
            return self.reply(200, bot.status)
        if u.path == '/api/classes':
            return self.reply(200, json.dumps([[k, nn.LABELS[k]] for k in sorted(nn.COCO80, key=lambda k: nn.LABELS[k])]), 'application/json')
        if u.path == '/api/seek':  # Find dock: search for the dock's IR beacon
            if bot.docked:
                return self.reply(409, 'already docked')
            if bot.pose is None:
                return self.reply(409, 'no odometry yet')
            bot.start_search(new=True, seek=True)
            return self.reply(200, bot.status)
        if u.path == '/api/home':
            if bot.docked:
                return self.reply(409, 'already docked')
            bot.bumps = 0
            ok = bot.start_return('returning to dock...')
            return self.reply(200, bot.status) if ok else self.reply(409, 'no breadcrumb trail (undock first)')
        if u.path == '/api/clearmap':
            bot.map = explore.Map(); return self.reply(200, 'map cleared')
        if u.path == '/api/frame':  # one JPEG; the page asks for the next when this one arrived (self-pacing)
            kind = q.get('k', ['view'])[0]
            if kind not in RENDER_DT:
                return self.reply(404, 'unknown picture')
            if kind == 'view':
                bot.view_seen = time.monotonic()
            span = float(q.get('span', ['6'])[0]) if kind == 'dmap' else 6.0
            if span not in DMAP_SPANS:
                return self.reply(400, 'span: one of ' + ', '.join(map(str, DMAP_SPANS)))
            jpg = bot.jpeg(kind, span)
            return self.reply(200, jpg, 'image/jpeg') if jpg else self.reply(503, 'no picture yet')
        if u.path == '/api/undock':
            ok = bot.act(bot.undock_c, Undock.Goal()); return self.reply(200 if ok else 503, 'undocking...' if ok else 'undock not available')
        if u.path == '/api/dock':
            ok = bot.act(bot.dock_c, Dock.Goal()); return self.reply(200 if ok else 503, 'docking...' if ok else 'dock not available')
        if u.path == '/api/sleep':  # standby where it stands, as on the dock; any page action (or Wake) wakes it
            if bot.searching or bot.returning:
                return self.reply(409, 'stop the search first')
            bot.drive(0.0, 0.0)
            bot.asleep = True
            if not bot.standby:
                bot.set_power(False)
            bot.status = 'asleep: LiDAR off, camera not used - press Wake, or drive'
            return self.reply(200, bot.status)
        self.reply(404, 'not found')

if __name__ == '__main__':  # importable for tests
    rclpy.init()
    cpu_governor('ondemand')  # a crash while in standby must not leave the CPU slow for driving
    bot = Bot()

    def spin():
        """ROS thread. When it ends (SIGTERM from systemctl stop/restart, or a crash) the whole process must go: else
        the web server keeps running with a dead ROS context, holds port 8000, and the restarted one can't bind."""
        code = 0
        try:
            rclpy.spin(bot)
        except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
            pass
        except BaseException:
            import traceback; traceback.print_exc()
            code = 1  # start.sh restarts it
        finally:
            os._exit(code)
    threading.Thread(target=spin, daemon=True).start()
    # pictures on 8002: browsers allow ~6 connections per host:port, pictures must not starve STOP on 8000
    threading.Thread(target=ThreadingHTTPServer(('0.0.0.0', 8002), H).serve_forever, daemon=True).start()
    ThreadingHTTPServer(('0.0.0.0', 8000), H).serve_forever()

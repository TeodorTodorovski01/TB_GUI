"""On the PC (in the SLAM container): records the robot's topics to a bag while it searches, returns or follows,
started and stopped by /tbgui/state (server.py, 1/s). Bags go to /bags (host: ~/tb_bags, the simulator's in
~/tb_bags/sim); the newest BAG_KEEP stay. No camera unless BAG_CAMERA=1 (~3 MB/s). Replay: ros2 bag play <dir>."""
import json, os, shutil, signal, subprocess, time
import rclpy
from rclpy.node import Node
from std_msgs.msg import String

OUT, KEEP, IDLE = '/bags', int(os.environ.get('BAG_KEEP', '30')), 10.0  # s without "active" -> the bag is closed
TOPICS = ['/scan', '/odom', '/tf', '/tf_static', '/cmd_vel', '/tbgui/state', '/hazard_detection', '/kidnap_status',
          '/ir_intensity', '/ir_opcode', '/dock_status', '/battery_state', '/oakd/nn/detections', '/pc/nn/detections',
          '/slam/map_odom', '/map', '/tbgui/odom', '/tbgui/ir_intensity', '/tbgui/cmd_vel']  # /tbgui/*: the Create 3's, via the robot
if os.environ.get('BAG_CAMERA') == '1':
    TOPICS.append('/oakd/rgb/preview/image_raw')

rclpy.init()
node = Node('tb_recorder')
log = node.get_logger()
rec = {'p': None, 'last': 0.0}


def prune():
    bags = sorted(d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d)) and d[:2] == '20')
    for d in bags[:-KEEP]:
        shutil.rmtree(os.path.join(OUT, d), ignore_errors=True)


def stop():
    p, rec['p'] = rec['p'], None
    try:  # SIGINT: rosbag closes the file properly (a killed one leaves a broken bag)
        os.killpg(p.pid, signal.SIGINT)
        p.wait(timeout=15)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    log.info('bag closed')


def on_state(m):
    try:
        s = json.loads(m.data)
    except ValueError:
        return
    if not s.get('active'):
        return
    rec['last'] = time.monotonic()
    if rec['p'] is None:
        prune()
        name = '_'.join(x for x in (time.strftime('%Y%m%d-%H%M%S'), s.get('run'), s.get('what')) if x)
        rec['p'] = subprocess.Popen(['ros2', 'bag', 'record', '-o', os.path.join(OUT, name), *TOPICS],
                                    start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        log.info(f'recording {name}')


def tick():
    p = rec['p']
    if p is not None and (time.monotonic() - rec['last'] > IDLE or p.poll() is not None):
        stop()


node.create_subscription(String, '/tbgui/state', on_state, 10)
node.create_timer(1.0, tick)
try:
    rclpy.spin(node)
finally:
    if rec['p'] is not None:
        stop()

#!/usr/bin/env python3
import os, time, threading
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from geometry_msgs.msg import TwistStamped
from irobot_create_msgs.action import Undock, Dock

DIR = os.path.dirname(os.path.abspath(__file__))
clamp = lambda v, lo, hi: max(lo, min(hi, v))

class Bot(Node):
    def __init__(self):
        super().__init__('web_ui')
        self.pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.undock_c = ActionClient(self, Undock, '/undock')
        self.dock_c = ActionClient(self, Dock, '/dock')
        self.last, self.moving = 0.0, False
        self.create_timer(0.1, self.watchdog)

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
        client.send_goal_async(goal)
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
            bot.drive(x, z); return self.reply(200, 'ok')
        if u.path == '/api/stop':
            bot.drive(0.0, 0.0); return self.reply(200, 'ok')
        if u.path == '/api/undock':
            ok = bot.act(bot.undock_c, Undock.Goal()); return self.reply(200 if ok else 503, 'undock' if ok else 'nema /undock')
        if u.path == '/api/dock':
            ok = bot.act(bot.dock_c, Dock.Goal()); return self.reply(200 if ok else 503, 'dock' if ok else 'nema /dock')
        self.reply(404, 'nema')

rclpy.init()
bot = Bot()
threading.Thread(target=rclpy.spin, args=(bot,), daemon=True).start()
ThreadingHTTPServer(('0.0.0.0', 8000), H).serve_forever()

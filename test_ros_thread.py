"""Web requests hand their work to the ROS thread (Bot.call). Needs ROS: run with .ci/test.sh (or on the Pi)."""
import threading, time, json, urllib.request
from http.server import ThreadingHTTPServer
import rclpy
import server

rclpy.init()
bot = server.bot = server.Bot()
spin = threading.Thread(target=rclpy.spin, args=(bot,), daemon=True)
spin.start()
web = ThreadingHTTPServer(('127.0.0.1', 0), server.H)
threading.Thread(target=web.serve_forever, daemon=True).start()
get = lambda p: urllib.request.urlopen(f'http://127.0.0.1:{web.server_port}{p}', timeout=5).read().decode()

me = threading.get_ident()
tid = bot.call(threading.get_ident)
assert tid != me and tid == bot.ros_tid, 'call() must run on the ROS thread'
try:
    bot.call(lambda: 1 / 0)
    raise AssertionError('exception not passed back')
except ZeroDivisionError:
    pass
assert get('/api/clearmap') == 'map cleared'
assert get('/api/stop') == 'STOPPED' and bot.status == 'STOPPED'
assert json.loads(get('/api/info'))['status'] == 'STOPPED'

# hammer: web threads driving / switching mode / reading while the ROS timers run - must not crash or hang
errs, end = [], time.monotonic() + 3
def hammer(p):
    while time.monotonic() < end:
        try:
            get(p)
        except Exception as e:
            if '409' not in str(e):  # e.g. mode switch refused: fine
                errs.append(f'{p}: {e}')
ts = [threading.Thread(target=hammer, args=(p,)) for p in
      ('/api/drive?x=0.05&z=0.1', '/api/drive?x=0&z=0', '/api/mode?m=color', '/api/info', '/api/wake', '/api/clearmap')]
[t.start() for t in ts]; [t.join() for t in ts]
assert not errs, errs[:3]
web.shutdown(); rclpy.shutdown(); spin.join(5)  # a spinning executor at exit aborts in C++ (test-only)
print('ros thread ok')

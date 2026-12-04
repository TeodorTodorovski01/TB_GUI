#!/usr/bin/env python3
"""On the PC: waits for the robot page's "Start on PC" button (pc_req in /api/info), asks on screen, then starts
SLAM + Nav2 (slam.sh) in a terminal that shows its log.   python3 pc/helper.py [robot ip]
pc/helper.sh install runs it at every login (systemd user service)."""
import json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROBOT = sys.argv[1] if len(sys.argv) > 1 else os.environ.get('TB_ROBOT', '192.168.110.160')
URL = f'http://{ROBOT}:8000/api/info'
SIM = ROBOT in ('localhost', '127.0.0.1')  # the PC simulator (.ci/demo.sh): its own container, ROS domain 42
NAME, ARG = ('tbslam-sim', 'sim ') if SIM else ('tbslam', '')


def running():
    try:  # podman can be busy for minutes (an image build holds its lock): then ask anyway
        r = subprocess.run(['podman', 'inspect', '-f', '{{.State.Running}}', NAME], capture_output=True, text=True, timeout=10)
    except subprocess.TimeoutExpired:
        return False
    return r.stdout.strip() == 'true'


def ask():
    q = ['zenity', '--question', '--title=TurtleBot', '--ok-label=Start', '--cancel-label=Not now',
         '--text=The robot asks to start SLAM + Nav2 on this PC.\nStart the container now?']
    try:
        return subprocess.run(q, timeout=55).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def start():
    cmd = f"bash -c '{HERE}/slam.sh {ARG}&& exec {HERE}/slam.sh {ARG}log'"
    try:
        subprocess.Popen(['ptyxis', '--new-window', '-x', cmd])
    except OSError:  # no ptyxis: start it without a window
        subprocess.Popen(['bash', '-c', f'{HERE}/slam.sh {ARG}'])


done = 0
while True:
    try:
        with urllib.request.urlopen(URL, timeout=3) as r:
            req = json.load(r).get('pc_req') or 0
    except Exception:  # robot off / elsewhere: keep waiting
        req = 0
    if req and req != done:  # each button press asks once
        done = req
        if not running() and ask():
            start()
    time.sleep(3)

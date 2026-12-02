"""Search runs on a USB stick, so a crash, a page reload or a charging break can carry on where it stopped.

    <stick>/runs/run_001, run_002, ...   one folder per search
        meta.json   what it looks for, when it started
        state.npz   map + look-around spots + breadcrumbs + dock pose (rewritten every 30 s / spot, atomically)
        log.txt     what it did, with health lines (CPU load, memory, temperature, power) for crash hunting
        end.json    written when the run is over: found it, STOP pressed, or searched everywhere

The newest run without end.json can be continued. No stick: RAM (/dev/shm) instead, which survives a server.py
crash but not a reboot - never the SD card.
"""
import os, re, json, time, threading
import numpy as np

USB = os.environ.get('TB_USB', '/mnt/tbusb')  # setup_usb.sh mounts the stick here
RAM = '/dev/shm/tb_runs'
_lock = threading.Lock()  # one writer at a time (saves run in a background thread)


def root():
    """(runs folder, 'USB' | 'RAM')."""
    if os.path.ismount(USB):
        p = os.path.join(USB, 'runs')
        try:
            os.makedirs(p, exist_ok=True)
            return p, 'USB'
        except OSError:  # automount with no stick in, read-only, full ...
            pass
    os.makedirs(RAM, exist_ok=True)
    return RAM, 'RAM'


def latest(base):
    runs = [(int(m.group(1)), d) for d in os.listdir(base) if (m := re.fullmatch(r'run_(\d+)', d))]
    return os.path.join(base, max(runs)[1]) if runs else None


def is_open(run):
    return bool(run) and not os.path.exists(os.path.join(run, 'end.json'))


def new(base, meta):
    last = latest(base)
    run = os.path.join(base, f'run_{int(re.search(r"(\d+)$", last).group(1)) + 1 if last else 1:03d}')
    os.makedirs(run)
    _write(run, 'meta.json', json.dumps({**meta, 'started': time.strftime('%Y-%m-%d %H:%M:%S')}).encode())
    return run


def meta(run):
    try:
        with open(os.path.join(run, 'meta.json')) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(run, name, data):
    """Write + fsync + rename: a crash or pulled power mid-write leaves the old file, never half a file."""
    p = os.path.join(run, name)
    with open(p + '.tmp', 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(p + '.tmp', p)


def save(run, state, arrays):
    """state: JSON-able dict, arrays: name -> numpy array."""
    import io
    b = io.BytesIO()
    np.savez_compressed(b, state=np.array(json.dumps(state)), **arrays)
    with _lock:
        _write(run, 'state.npz', b.getvalue())


def load(run):
    """(state dict, arrays dict); raises if missing or broken."""
    with np.load(os.path.join(run, 'state.npz')) as z:
        return json.loads(str(z['state'])), {k: z[k] for k in z.files if k != 'state'}


def end(run, reason, found=False):
    with _lock:
        _write(run, 'end.json', json.dumps({'reason': reason, 'found': found,
                                            'ended': time.strftime('%Y-%m-%d %H:%M:%S')}).encode())


def log(run, line):
    try:
        with open(os.path.join(run, 'log.txt'), 'a') as f:
            f.write(time.strftime('%H:%M:%S ') + line + '\n')
    except OSError:
        pass


def health():
    """One line for log.txt: what to look at after a crash (memory creeping up, overheating, undervoltage)."""
    def read(p, f=lambda s: s.strip()):
        try:
            with open(p) as fh:
                return f(fh.read())
        except (OSError, ValueError):
            return '?'
    rss = read('/proc/self/status', lambda s: int(re.search(r'VmRSS:\s+(\d+)', s).group(1)) // 1024)
    temp = read('/sys/class/thermal/thermal_zone0/temp', lambda s: int(s) // 1000)
    # Pi firmware flags: 0x1 undervoltage now, 0x4 throttled now, 0x10000 undervoltage happened since boot
    thr = read('/sys/devices/platform/soc/soc:firmware/get_throttled')
    return f'load {os.getloadavg()[0]:.1f} | server {rss} MB | {temp} C | throttled {thr}'

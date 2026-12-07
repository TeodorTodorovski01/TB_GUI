#!/usr/bin/env python3
"""Audio file -> a buzzer song in songs.json (the robot's song picker). One note at a time: the loudest pitch of each
1/16 s (harmonic product spectrum), so a full band comes out rough; an instrumental with a clear lead works best.
    python3 pc/mp3song.py FILE "Name" [--start S] [--len S] [--max N]     (needs ffmpeg; then ./deploy.sh)
Notes are moved by octaves into the buzzer's range (G3..C6): low guitar riffs are inaudible on it otherwise."""
import argparse, json, os, subprocess
import numpy as np

SR, HOP, WIN = 16000, 1000, 4096  # 1/16 s steps, 256 ms window (4 Hz bins: enough for low notes)
LO, HI = 55, 84  # MIDI range the buzzer plays well


def notes(x, max_n):
    w, out = np.hanning(WIN), []
    rms = np.array([np.sqrt(np.mean(x[i:i + WIN] ** 2)) for i in range(0, len(x) - WIN, HOP)])
    quiet = 0.15 * np.median(rms)
    for k, i in enumerate(range(0, len(x) - WIN, HOP)):
        if rms[k] < quiet:
            out.append(0); continue
        s = np.abs(np.fft.rfft(x[i:i + WIN] * w, 2 * WIN))  # 2x zero padding: ~2 Hz per bin
        hps = s.copy()
        for h in (2, 3):
            hps[:len(s) // h] *= s[::h][:len(s) // h]
        f = np.fft.rfftfreq(2 * WIN, 1 / SR)
        band = (f > 70) & (f < 1000)
        m = 69 + 12 * np.log2(f[band][np.argmax(hps[band])] / 440)
        m = int(round(m))
        while m < LO: m += 12
        while m > HI: m -= 12
        out.append(m)
    out = [sorted(out[max(0, k - 1):k + 2])[len(out[max(0, k - 1):k + 2]) // 2] for k in range(len(out))]  # median of 3
    song = []  # [MIDI, seconds]: runs joined, single 1/16 s blips folded into the note before
    for m in out:
        if song and (song[-1][0] == m or (m and song[-1][1] < 2 * HOP / SR)):
            song[-1][1] += HOP / SR
        else:
            song.append([m, HOP / SR])
    return [[m, round(d, 3)] for m, d in song[:max_n]]


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('file'); a.add_argument('name')
    a.add_argument('--start', type=float, default=0.0); a.add_argument('--len', type=float, default=60.0)
    a.add_argument('--max', type=int, default=300, help='notes at most (the Create 3 gets them in one message)')
    o = a.parse_args()
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', str(o.start), '-t', str(o.len), '-i', o.file, '-ac', '1',
                          '-ar', str(SR), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    song = notes(np.frombuffer(raw, np.float32), o.max)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'songs.json')
    songs = json.load(open(path, encoding='utf-8')) if os.path.exists(path) else {}
    songs[o.name] = {'bpm': 60, 'times': 1, 'notes': song}  # bpm 60: a beat is a second
    json.dump(songs, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
    print(f'{o.name}: {len(song)} notes, {sum(d for _, d in song):.0f} s -> songs.json')
